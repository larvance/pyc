//! Structured control-flow lowering: `for` / `for..range`, `try/except/except*/finally`, and `with`.

use pyc_ast::{Expr, StmtFor, StmtTry, StmtWith};
use pyc_sema::VarClassification;

use crate::ir::{BinOpKind, CmpKind, IrOp, IrType, Terminator};

use super::LoopTarget;
use super::builder::FnBuilder;
use super::prescan::eval_const_i64;

impl<'m, 'a> FnBuilder<'m, 'a> {
    pub(super) fn lower_for(&mut self, f: &'a StmtFor) {
        if f.is_async {
            let iter_src = self.lower_expr(&f.iter);
            let aiter_fn = self.emit(IrType::Dyn, IrOp::GetAttr(iter_src, "__aiter__".to_owned()));
            self.check_exc();
            let it_val = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: aiter_fn,
                    args: Vec::new(),
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            self.check_exc();
            let it_loc = self.new_temp_local("aiter");
            self.emit(IrType::Dyn, IrOp::StoreLocal(it_loc, it_val));
            let item_loc = self.new_temp_local("aitem");

            let head_bb = self.new_block();
            let catch_stop_bb = self.new_block();
            let reraise_bb = self.new_block();
            let body_bb = self.new_block();
            let else_bb = self.new_block();
            let exit_bb = self.new_block();

            self.terminate(Terminator::jump(head_bb));

            self.cur_bb = head_bb;
            self.exc_stack.push(catch_stop_bb);
            let it = self.emit(IrType::Dyn, IrOp::LoadLocal(it_loc));
            let anext_fn = self.emit(IrType::Dyn, IrOp::GetAttr(it, "__anext__".to_owned()));
            self.check_exc();
            let aw = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: anext_fn,
                    args: Vec::new(),
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            self.check_exc();
            let next_v = self.lower_await_val(aw);
            self.exc_stack.pop();
            self.emit(IrType::Dyn, IrOp::StoreLocal(item_loc, next_v));
            if !self.is_terminated() {
                self.terminate(Terminator::jump(body_bb));
            }

            self.cur_bb = catch_stop_bb;
            let saved_exc = self.emit(IrType::Dyn, IrOp::GetExc);
            let exc_loc = self.new_temp_local("afor_exc");
            self.emit(IrType::Dyn, IrOp::StoreLocal(exc_loc, saved_exc));
            self.emit(IrType::Dyn, IrOp::ClearExc);
            let stop_cls = self.emit(
                IrType::Dyn,
                IrOp::LoadGlobal("StopAsyncIteration".to_owned()),
            );
            let cur_e = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
            let is_stop = self.emit(IrType::Bool, IrOp::ExcMatches(cur_e, stop_cls));
            self.terminate(Terminator::branch(is_stop, else_bb, reraise_bb));

            self.cur_bb = reraise_bb;
            let orig_e = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
            self.emit(IrType::Dyn, IrOp::Raise(Some(orig_e)));
            let outer = self.active_exc_target();
            self.terminate(Terminator::jump(outer));

            self.loop_stack.push(LoopTarget {
                break_bb: exit_bb,
                continue_bb: head_bb,
                finally_depth: self.finally_stack.len(),
                handled_exc_depth: self.handled_exc_depth,
            });
            self.cur_bb = body_bb;
            let cur_item = self.emit(IrType::Dyn, IrOp::LoadLocal(item_loc));
            self.lower_assign_target(&f.target, cur_item);
            self.lower_stmts(&f.body);
            if !self.is_terminated() {
                self.terminate(Terminator::jump(head_bb));
            }
            self.loop_stack.pop();

            self.cur_bb = else_bb;
            self.last_line = 0;
            self.lower_stmts(&f.orelse);
            if !self.is_terminated() {
                self.terminate(Terminator::jump(exit_bb));
            }

            self.cur_bb = exit_bb;
            self.last_line = 0;
            return;
        }

        // Fast path: `for target in range(stop)` / `range(start, stop)` / `range(start, stop, const_step)`
        // when `range` is unshadowed -> emits clean numeric counter loop that Phase 4 unboxes to native `i64`!
        if self.try_lower_for_range(f) {
            return;
        }

        let for_line = self.mod_lowerer.line_of(f.range);
        let iter_src = self.lower_expr(&f.iter);
        let it_val = self.emit(IrType::Dyn, IrOp::GetIter(iter_src));
        self.check_exc();
        let it_loc = self.new_temp_local("iter");
        self.emit(IrType::Dyn, IrOp::StoreLocal(it_loc, it_val));

        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let else_bb = self.new_block();
        let exit_bb = self.new_block();

        self.terminate(Terminator::jump(head_bb));

        self.cur_bb = head_bb;
        if self.mod_lowerer.uses_tracing && for_line > 0 {
            self.emit(IrType::Dyn, IrOp::SetLine(for_line));
            self.last_line = for_line;
        }
        let it = self.emit(IrType::Dyn, IrOp::LoadLocal(it_loc));
        let next_v = self.emit(IrType::Dyn, IrOp::IterNext(it));
        self.check_exc();
        let is_stop = self.emit(IrType::Bool, IrOp::IsStopIter(next_v));
        self.terminate(Terminator::branch(is_stop, else_bb, body_bb));

        self.loop_stack.push(LoopTarget {
            break_bb: exit_bb,
            continue_bb: head_bb,
            finally_depth: self.finally_stack.len(),
            handled_exc_depth: self.handled_exc_depth,
        });
        self.cur_bb = body_bb;
        self.lower_assign_target(&f.target, next_v);
        self.lower_stmts(&f.body);
        if !self.is_terminated() {
            self.terminate(Terminator::jump(head_bb));
        }
        self.loop_stack.pop();

        self.cur_bb = else_bb;
        self.last_line = 0;
        self.lower_stmts(&f.orelse);
        if !self.is_terminated() {
            self.terminate(Terminator::jump(exit_bb));
        }

        self.cur_bb = exit_bb;
        self.last_line = 0;
    }

    pub(super) fn try_lower_for_range(&mut self, f: &'a StmtFor) -> bool {
        if !self.mod_lowerer.range_unshadowed {
            return false;
        }
        let Expr::Call(call) = &*f.iter else {
            return false;
        };
        if !call.keywords.is_empty() || call.args.is_empty() || call.args.len() > 3 {
            return false;
        }
        if call.args.iter().any(|a| {
            matches!(
                a,
                Expr::Starred(_)
                    | Expr::FloatLiteral(_)
                    | Expr::StringLiteral(_)
                    | Expr::BytesLiteral(_)
                    | Expr::NoneLiteral(_)
            )
        }) {
            return false;
        }
        let Expr::Name(callee) = &*call.func else {
            return false;
        };
        if self.mod_lowerer.interner.resolve(callee.id) != "range" {
            return false;
        }
        if self.mod_lowerer.sema.classify(self.scope_id, callee.id)
            != VarClassification::GlobalImplicit
        {
            return false;
        }

        // Fast-lower 1-arg, 2-arg, and 3-arg `range(...)` (both constant and variable `step`).
        let step_const_opt: Option<i64> = if call.args.len() == 3 {
            if let Some(k) = eval_const_i64(&call.args[2]) {
                if k == 0 {
                    return false;
                }
                Some(k)
            } else {
                None
            }
        } else {
            Some(1)
        };

        let (start_v, stop_v) = if call.args.len() == 1 {
            let start = self.emit_boxed_int(0);
            let stop = self.lower_expr(&call.args[0]);
            (start, stop)
        } else {
            let start = self.lower_expr(&call.args[0]);
            let stop = self.lower_expr(&call.args[1]);
            (start, stop)
        };
        let step_var_v = if step_const_opt.is_none() {
            Some(self.lower_expr(&call.args[2]))
        } else {
            None
        };

        let cur_loc = self.new_temp_local("range_i");
        let stop_loc = self.new_temp_local("range_stop");
        self.emit(IrType::Dyn, IrOp::StoreLocal(cur_loc, start_v));
        self.emit(IrType::Dyn, IrOp::StoreLocal(stop_loc, stop_v));

        let (step_loc_opt, pos_loc_opt) = if let Some(sv) = step_var_v {
            let sloc = self.new_temp_local("range_step");
            self.emit(IrType::Dyn, IrOp::StoreLocal(sloc, sv));
            let zero_v = self.emit_boxed_int(0);
            let eq0_d = self.emit(IrType::Dyn, IrOp::DynCmp(CmpKind::Eq, sv, zero_v));
            self.check_exc();
            let eq0 = self.emit(IrType::Bool, IrOp::DynTruthy(eq0_d));
            let err_bb = self.new_block();
            let ok_bb = self.new_block();
            self.terminate(Terminator::branch(eq0, err_bb, ok_bb));
            self.cur_bb = err_bb;
            let range_fn = self.emit(IrType::Dyn, IrOp::LoadGlobal("range".to_owned()));
            self.check_exc();
            let _ = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: range_fn,
                    args: vec![start_v, stop_v, sv],
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            self.check_exc();
            self.terminate(Terminator::jump(ok_bb));
            self.cur_bb = ok_bb;
            let zero2 = self.emit_boxed_int(0);
            let gt0_d = self.emit(IrType::Dyn, IrOp::DynCmp(CmpKind::Gt, sv, zero2));
            self.check_exc();
            let ploc = self.new_temp_local("range_pos");
            self.emit(IrType::Dyn, IrOp::StoreLocal(ploc, gt0_d));
            (Some(sloc), Some(ploc))
        } else {
            (None, None)
        };

        let for_line = self.mod_lowerer.line_of(f.range);
        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let step_bb = self.new_block();
        let else_bb = self.new_block();
        let exit_bb = self.new_block();

        self.terminate(Terminator::jump(head_bb));

        self.cur_bb = head_bb;
        if self.mod_lowerer.uses_tracing && for_line > 0 {
            self.emit(IrType::Dyn, IrOp::SetLine(for_line));
            self.last_line = for_line;
        }
        let cur = self.emit(IrType::Dyn, IrOp::LoadLocal(cur_loc));
        let stop = self.emit(IrType::Dyn, IrOp::LoadLocal(stop_loc));
        if let Some(step_const) = step_const_opt {
            let cmp_op = if step_const > 0 {
                CmpKind::Lt
            } else {
                CmpKind::Gt
            };
            let cmp_dyn = self.emit(IrType::Dyn, IrOp::DynCmp(cmp_op, cur, stop));
            self.check_exc();
            let cond = self.emit(IrType::Bool, IrOp::DynTruthy(cmp_dyn));
            self.terminate(Terminator::Branch {
                cond,
                then_bb: body_bb,
                else_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            });
        } else {
            let ploc = pos_loc_opt.unwrap_or(cur_loc);
            let pv = self.emit(IrType::Dyn, IrOp::LoadLocal(ploc));
            let is_pos = self.emit(IrType::Bool, IrOp::DynTruthy(pv));
            let pos_cmp_bb = self.new_block();
            let neg_cmp_bb = self.new_block();
            self.terminate(Terminator::branch(is_pos, pos_cmp_bb, neg_cmp_bb));
            self.cur_bb = pos_cmp_bb;
            let cmp_lt = self.emit(IrType::Dyn, IrOp::DynCmp(CmpKind::Lt, cur, stop));
            self.check_exc();
            let cond_lt = self.emit(IrType::Bool, IrOp::DynTruthy(cmp_lt));
            self.terminate(Terminator::Branch {
                cond: cond_lt,
                then_bb: body_bb,
                else_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            });
            self.cur_bb = neg_cmp_bb;
            let cmp_gt = self.emit(IrType::Dyn, IrOp::DynCmp(CmpKind::Gt, cur, stop));
            self.check_exc();
            let cond_gt = self.emit(IrType::Bool, IrOp::DynTruthy(cmp_gt));
            self.terminate(Terminator::Branch {
                cond: cond_gt,
                then_bb: body_bb,
                else_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            });
        }

        self.loop_stack.push(LoopTarget {
            break_bb: exit_bb,
            continue_bb: step_bb,
            finally_depth: self.finally_stack.len(),
            handled_exc_depth: self.handled_exc_depth,
        });
        self.cur_bb = body_bb;
        let cur_for_body = self.emit(IrType::Dyn, IrOp::LoadLocal(cur_loc));
        self.lower_assign_target(&f.target, cur_for_body);
        self.lower_stmts(&f.body);
        if !self.is_terminated() {
            self.terminate(Terminator::jump(step_bb));
        }
        self.loop_stack.pop();

        self.cur_bb = step_bb;
        let cur2 = self.emit(IrType::Dyn, IrOp::LoadLocal(cur_loc));
        let step_v = if let Some(step_const) = step_const_opt {
            self.emit_boxed_int(step_const)
        } else {
            let sloc = step_loc_opt.unwrap_or(cur_loc);
            self.emit(IrType::Dyn, IrOp::LoadLocal(sloc))
        };
        let next = self.emit(IrType::Dyn, IrOp::DynBinOp(BinOpKind::Add, cur2, step_v));
        self.check_exc();
        self.emit(IrType::Dyn, IrOp::StoreLocal(cur_loc, next));
        self.terminate(Terminator::jump(head_bb));

        self.cur_bb = else_bb;
        self.last_line = 0;
        self.lower_stmts(&f.orelse);
        if !self.is_terminated() {
            self.terminate(Terminator::jump(exit_bb));
        }

        self.cur_bb = exit_bb;
        self.last_line = 0;
        true
    }

    pub(super) fn lower_try(&mut self, t: &'a StmtTry) {
        let has_handlers = !t.handlers.is_empty();
        let has_finally = !t.finalbody.is_empty();

        let dispatch_bb = self.new_block();
        let orelse_bb = self.new_block();
        let finally_normal_bb = self.new_block();
        let finally_exc_bb = self.new_block();
        let after_bb = self.new_block();

        let body_exc_target = if has_handlers {
            dispatch_bb
        } else if has_finally {
            finally_exc_bb
        } else {
            self.active_exc_target()
        };

        if has_finally {
            self.finally_stack.push(&t.finalbody);
        }
        self.exc_stack.push(body_exc_target);
        self.lower_stmts(&t.body);
        self.exc_stack.pop();

        if !self.is_terminated() {
            self.terminate(Terminator::jump(orelse_bb));
        }

        // Normal `else:` clause (runs only if `try` body did not raise).
        self.cur_bb = orelse_bb;
        if has_finally {
            self.exc_stack.push(finally_exc_bb);
        }
        self.lower_stmts(&t.orelse);
        if has_finally {
            self.exc_stack.pop();
        }
        if !self.is_terminated() {
            self.terminate(Terminator::jump(finally_normal_bb));
        }

        // Exception dispatch block (`except` clauses).
        if has_handlers {
            self.cur_bb = dispatch_bb;
            let saved_exc = self.emit(IrType::Dyn, IrOp::GetExc);
            let exc_loc = self.new_temp_local("exc");
            self.emit(IrType::Dyn, IrOp::StoreLocal(exc_loc, saved_exc));
            self.emit(IrType::Dyn, IrOp::ClearExc);

            // Handlers run with `finally_exc_bb` active if there's a `finally`.
            if has_finally {
                self.exc_stack.push(finally_exc_bb);
            }

            if t.is_star {
                // PEP 654 `try ... except*`: split `ExceptionGroup` across EVERY matching handler!
                let raised_loc = self.new_temp_local("eg_raised");
                let empty_list = self.emit(IrType::Dyn, IrOp::MakeList(Vec::new()));
                self.emit(IrType::Dyn, IrOp::StoreLocal(raised_loc, empty_list));
                let after_handlers_bb = self.new_block();

                for handler in &t.handlers {
                    let check_bb = self.new_block();
                    let run_bb = self.new_block();
                    let handler_exc_bb = self.new_block();
                    let next_bb = self.new_block();

                    let cur_unhandled = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
                    let none_v = self.emit_none();
                    let is_none_v = self.emit(
                        IrType::Dyn,
                        IrOp::DynCmp(CmpKind::Is, cur_unhandled, none_v),
                    );
                    let is_none = self.emit(IrType::Bool, IrOp::DynTruthy(is_none_v));
                    self.terminate(Terminator::branch(is_none, after_handlers_bb, check_bb));

                    self.cur_bb = check_bb;
                    if let Some(ty_expr) = &handler.type_ {
                        let ty_val = self.lower_expr(ty_expr);
                        let cur_u = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
                        let pair = self.emit(IrType::Dyn, IrOp::ExcGroupSplit(cur_u, ty_val));
                        self.check_exc();
                        let matched = self.emit(IrType::Dyn, IrOp::UnpackGet(pair, 0));
                        let rest = self.emit(IrType::Dyn, IrOp::UnpackGet(pair, 1));
                        self.emit(IrType::Dyn, IrOp::StoreLocal(exc_loc, rest));
                        let matched_loc = self.new_temp_local("eg_matched");
                        self.emit(IrType::Dyn, IrOp::StoreLocal(matched_loc, matched));

                        let n2 = self.emit_none();
                        let m_is_none_v =
                            self.emit(IrType::Dyn, IrOp::DynCmp(CmpKind::Is, matched, n2));
                        let m_is_none = self.emit(IrType::Bool, IrOp::DynTruthy(m_is_none_v));
                        self.terminate(Terminator::branch(m_is_none, next_bb, run_bb));

                        self.cur_bb = run_bb;
                        self.last_line = 0;
                        let mv0 = self.emit(IrType::Dyn, IrOp::LoadLocal(matched_loc));
                        self.emit(IrType::Dyn, IrOp::PushHandledExc(mv0));
                        if let Some(name) = handler.name {
                            self.store_symbol(name, mv0);
                        }
                        self.exc_stack.push(handler_exc_bb);
                        self.handled_exc_depth += 1;
                        self.lower_stmts(&handler.body);
                        self.handled_exc_depth -= 1;
                        self.exc_stack.pop();
                        if !self.is_terminated() {
                            self.emit(IrType::Dyn, IrOp::PopHandledExc);
                            self.terminate(Terminator::jump(next_bb));
                        }

                        self.cur_bb = handler_exc_bb;
                        let new_e = self.emit(IrType::Dyn, IrOp::GetExc);
                        self.emit(IrType::Dyn, IrOp::ClearExc);
                        self.emit(IrType::Dyn, IrOp::PopHandledExc);
                        let rl = self.emit(IrType::Dyn, IrOp::LoadLocal(raised_loc));
                        self.emit(IrType::Dyn, IrOp::ListAppend(rl, new_e));
                        self.terminate(Terminator::jump(next_bb));
                    } else {
                        self.terminate(Terminator::jump(next_bb));
                    }

                    self.cur_bb = next_bb;
                }

                if !self.is_terminated() {
                    self.terminate(Terminator::jump(after_handlers_bb));
                }

                self.cur_bb = after_handlers_bb;
                if has_finally {
                    self.exc_stack.pop();
                }

                // Append remaining unhandled exception (if not None) into `raised_list`, then raise if non-empty.
                let rem_u = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
                let n3 = self.emit_none();
                let rem_is_none_v = self.emit(IrType::Dyn, IrOp::DynCmp(CmpKind::Is, rem_u, n3));
                let rem_is_none = self.emit(IrType::Bool, IrOp::DynTruthy(rem_is_none_v));
                let add_rem_bb = self.new_block();
                let check_raise_bb = self.new_block();
                self.terminate(Terminator::branch(rem_is_none, check_raise_bb, add_rem_bb));

                self.cur_bb = add_rem_bb;
                let rl2 = self.emit(IrType::Dyn, IrOp::LoadLocal(raised_loc));
                let rem_u2 = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
                self.emit(IrType::Dyn, IrOp::ListAppend(rl2, rem_u2));
                self.terminate(Terminator::jump(check_raise_bb));

                self.cur_bb = check_raise_bb;
                let rl3 = self.emit(IrType::Dyn, IrOp::LoadLocal(raised_loc));
                let rlen = self.emit(IrType::Int64, IrOp::SeqLen(rl3));
                let zero = self.emit(IrType::Int64, IrOp::ConstInt(0));
                let is_empty = self.emit(IrType::Bool, IrOp::IntCmp(CmpKind::Eq, rlen, zero));
                let do_raise_bb = self.new_block();
                self.terminate(Terminator::branch(is_empty, finally_normal_bb, do_raise_bb));

                self.cur_bb = do_raise_bb;
                let rl4 = self.emit(IrType::Dyn, IrOp::LoadLocal(raised_loc));
                let rlen2 = self.emit(IrType::Int64, IrOp::SeqLen(rl4));
                let one = self.emit(IrType::Int64, IrOp::ConstInt(1));
                let is_one = self.emit(IrType::Bool, IrOp::IntCmp(CmpKind::Eq, rlen2, one));
                let raise_one_bb = self.new_block();
                let raise_group_bb = self.new_block();
                self.terminate(Terminator::branch(is_one, raise_one_bb, raise_group_bb));

                let target = if has_finally {
                    finally_exc_bb
                } else {
                    self.active_exc_target()
                };

                self.cur_bb = raise_one_bb;
                let rl5 = self.emit(IrType::Dyn, IrOp::LoadLocal(raised_loc));
                let only_exc = self.emit(IrType::Dyn, IrOp::UnpackGet(rl5, 0));
                self.emit(IrType::Dyn, IrOp::Raise(Some(only_exc)));
                self.terminate(Terminator::jump(target));

                self.cur_bb = raise_group_bb;
                let eg_cls = self.emit(IrType::Dyn, IrOp::LoadGlobal("ExceptionGroup".to_owned()));
                let empty_msg = self.emit(IrType::Dyn, IrOp::ConstStr(String::new()));
                let rl6 = self.emit(IrType::Dyn, IrOp::LoadLocal(raised_loc));
                let eg_obj = self.emit(
                    IrType::Dyn,
                    IrOp::CallDyn {
                        callee: eg_cls,
                        args: vec![empty_msg, rl6],
                        kw_names: Vec::new(),
                        kw_vals: Vec::new(),
                    },
                );
                self.emit(IrType::Dyn, IrOp::Raise(Some(eg_obj)));
                self.terminate(Terminator::jump(target));
            } else {
                for handler in &t.handlers {
                    let h_line = self.mod_lowerer.line_of(handler.range);
                    if h_line > 0 {
                        self.emit(IrType::Dyn, IrOp::SetLine(h_line));
                        self.last_line = h_line;
                    }
                    let handler_bb = self.new_block();
                    let handler_pop_exc_bb = self.new_block();
                    let next_bb = self.new_block();
                    if let Some(ty_expr) = &handler.type_ {
                        let ty_val = self.lower_expr(ty_expr);
                        let cur_exc = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
                        let matched = self.emit(IrType::Bool, IrOp::ExcMatches(cur_exc, ty_val));
                        self.terminate(Terminator::branch(matched, handler_bb, next_bb));
                    } else {
                        self.terminate(Terminator::jump(handler_bb));
                    }

                    let outer_exc_target = self.active_exc_target();
                    self.cur_bb = handler_bb;
                    let cur_exc = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
                    self.emit(IrType::Dyn, IrOp::PushHandledExc(cur_exc));
                    if let Some(name) = handler.name {
                        self.store_symbol(name, cur_exc);
                    }
                    self.exc_stack.push(handler_pop_exc_bb);
                    self.handled_exc_depth += 1;
                    self.last_line = 0;
                    self.lower_stmts(&handler.body);
                    self.handled_exc_depth -= 1;
                    self.exc_stack.pop();
                    if !self.is_terminated() {
                        self.emit(IrType::Dyn, IrOp::PopHandledExc);
                        self.terminate(Terminator::jump(finally_normal_bb));
                    }

                    self.cur_bb = handler_pop_exc_bb;
                    self.emit(IrType::Dyn, IrOp::PopHandledExc);
                    self.terminate(Terminator::jump(outer_exc_target));

                    self.cur_bb = next_bb;
                }

                if has_finally {
                    self.exc_stack.pop();
                }

                // No handler matched -> re-raise saved exception.
                let unhandled = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
                self.emit(IrType::Dyn, IrOp::Raise(Some(unhandled)));
                let target = if has_finally {
                    finally_exc_bb
                } else {
                    self.active_exc_target()
                };
                self.terminate(Terminator::jump(target));
            }
        }

        if has_finally {
            self.finally_stack.pop();

            // Normal `finally` path.
            self.cur_bb = finally_normal_bb;
            self.last_line = 0;
            self.lower_stmts(&t.finalbody);
            if !self.is_terminated() {
                self.terminate(Terminator::jump(after_bb));
            }

            // Exception `finally` path: save pending exc, run `finalbody`, re-raise if still active.
            self.cur_bb = finally_exc_bb;
            self.last_line = 0;
            let saved = self.emit(IrType::Dyn, IrOp::GetExc);
            let exc_loc = self.new_temp_local("fin_exc");
            self.emit(IrType::Dyn, IrOp::StoreLocal(exc_loc, saved));
            self.emit(IrType::Dyn, IrOp::ClearExc);
            self.lower_stmts(&t.finalbody);
            if !self.is_terminated() {
                let reraise_v = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
                self.emit(IrType::Dyn, IrOp::Raise(Some(reraise_v)));
                let outer = self.active_exc_target();
                self.terminate(Terminator::jump(outer));
            }
        } else {
            self.cur_bb = finally_normal_bb;
            self.terminate(Terminator::jump(after_bb));
        }

        self.cur_bb = after_bb;
        self.last_line = 0;
    }

    pub(super) fn lower_with(&mut self, w: &'a StmtWith) {
        let enter_attr = if w.is_async {
            "__aenter__"
        } else {
            "__enter__"
        };
        let exit_attr = if w.is_async { "__aexit__" } else { "__exit__" };

        let mut mgr_locs = Vec::with_capacity(w.items.len());
        for item in &w.items {
            let mgr = self.lower_expr(&item.context_expr);
            let mgr_loc = self.new_temp_local("ctxmgr");
            self.emit(IrType::Dyn, IrOp::StoreLocal(mgr_loc, mgr));
            let enter_fn = self.emit(IrType::Dyn, IrOp::GetAttr(mgr, enter_attr.to_owned()));
            self.check_exc();
            let mut entered = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: enter_fn,
                    args: Vec::new(),
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            self.check_exc();
            if w.is_async {
                entered = self.lower_await_val(entered);
            }
            if let Some(vars) = &item.optional_vars {
                self.lower_assign_target(vars, entered);
            }
            mgr_locs.push(mgr_loc);
        }

        let exc_bb = self.new_block();
        let normal_exit_bb = self.new_block();
        let after_bb = self.new_block();

        self.exc_stack.push(exc_bb);
        self.lower_stmts(&w.body);
        self.exc_stack.pop();
        if !self.is_terminated() {
            self.terminate(Terminator::jump(normal_exit_bb));
        }

        // Normal exit: call `__exit__`/`__aexit__(None, None, None)` in reverse order.
        self.cur_bb = normal_exit_bb;
        for &mgr_loc in mgr_locs.iter().rev() {
            let mgr = self.emit(IrType::Dyn, IrOp::LoadLocal(mgr_loc));
            let exit_fn = self.emit(IrType::Dyn, IrOp::GetAttr(mgr, exit_attr.to_owned()));
            self.check_exc();
            let n1 = self.emit_none();
            let n2 = self.emit_none();
            let n3 = self.emit_none();
            let res = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: exit_fn,
                    args: vec![n1, n2, n3],
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            self.check_exc();
            if w.is_async {
                let _ = self.lower_await_val(res);
            }
        }
        if !self.is_terminated() {
            self.terminate(Terminator::jump(after_bb));
        }

        // Exception exit: call `__exit__`/`__aexit__(type(exc), exc, None)` in reverse order; suppress if truthy.
        self.cur_bb = exc_bb;
        let saved = self.emit(IrType::Dyn, IrOp::GetExc);
        let exc_loc = self.new_temp_local("with_exc");
        self.emit(IrType::Dyn, IrOp::StoreLocal(exc_loc, saved));
        self.emit(IrType::Dyn, IrOp::ClearExc);
        let suppressed_loc = self.new_temp_local("suppressed");
        let f_val = self.emit_boxed_bool(false);
        self.emit(IrType::Dyn, IrOp::StoreLocal(suppressed_loc, f_val));

        for &mgr_loc in mgr_locs.iter().rev() {
            let mgr = self.emit(IrType::Dyn, IrOp::LoadLocal(mgr_loc));
            let exit_fn = self.emit(IrType::Dyn, IrOp::GetAttr(mgr, exit_attr.to_owned()));
            self.check_exc();
            let cur_exc = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
            let type_fn = self.emit(IrType::Dyn, IrOp::LoadGlobal("type".to_owned()));
            let exc_ty = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: type_fn,
                    args: vec![cur_exc],
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            let tb = self.emit_none();
            let mut res = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: exit_fn,
                    args: vec![exc_ty, cur_exc, tb],
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            self.check_exc();
            if w.is_async {
                res = self.lower_await_val(res);
            }
            let is_sup = self.emit(IrType::Bool, IrOp::DynTruthy(res));
            let sup_bb = self.new_block();
            let cont_bb = self.new_block();
            self.terminate(Terminator::branch(is_sup, sup_bb, cont_bb));
            self.cur_bb = sup_bb;
            let t_val = self.emit_boxed_bool(true);
            self.emit(IrType::Dyn, IrOp::StoreLocal(suppressed_loc, t_val));
            self.terminate(Terminator::jump(cont_bb));
            self.cur_bb = cont_bb;
        }

        let sup_v = self.emit(IrType::Dyn, IrOp::LoadLocal(suppressed_loc));
        let sup_b = self.emit(IrType::Bool, IrOp::DynTruthy(sup_v));
        let reraise_bb = self.new_block();
        self.terminate(Terminator::branch(sup_b, after_bb, reraise_bb));

        self.cur_bb = reraise_bb;
        let orig_exc = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
        self.emit(IrType::Dyn, IrOp::Raise(Some(orig_exc)));
        let outer = self.active_exc_target();
        self.terminate(Terminator::jump(outer));

        self.cur_bb = after_bb;
    }
}
