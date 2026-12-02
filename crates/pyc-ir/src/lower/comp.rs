//! Comprehension and generator-expression lowering (including bounded range list comprehensions).

use pyc_ast::{Comprehension, Expr};
use pyc_sema::VarClassification;
use pyc_source::TextRange;

use crate::ir::{BinOpKind, CmpKind, IrOp, IrType, LocalId, Terminator, ValueId};

use super::builder::FnBuilder;

impl<'m, 'a> FnBuilder<'m, 'a> {
    pub(super) fn lower_comprehension(
        &mut self,
        range: TextRange,
        kind: CompKind<'a>,
        generators: &'a [Comprehension],
    ) -> ValueId {
        if generators.is_empty() {
            return self.emit(IrType::Dyn, IrOp::MakeList(Vec::new()));
        }
        // Phase 16: `[elt for t in range(stop)]` (single generator, no filters, unshadowed `range`)
        // evaluates `stop` in the enclosing scope and lowers a counted `__range_i_*` loop inside the
        // comprehension body so `array_fusion` can preallocate and vectorize the output buffer.
        let range_stop_expr: Option<&'a Expr> = self.comprehension_range_stop(&kind, generators);
        if let Some(stop_expr) = range_stop_expr {
            return self.lower_range_list_comprehension(range, kind, generators, stop_expr);
        }
        // Evaluate outermost iterable in the enclosing scope (exact Python 3 semantics!).
        let outer_iter_src = self.lower_expr(&generators[0].iter);
        let outer_iter = if generators[0].is_async {
            let aiter_fn = self.emit(
                IrType::Dyn,
                IrOp::GetAttr(outer_iter_src, "__aiter__".to_owned()),
            );
            self.check_exc();
            let it = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: aiter_fn,
                    args: Vec::new(),
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            self.check_exc();
            it
        } else {
            let it = self.emit(IrType::Dyn, IrOp::GetIter(outer_iter_src));
            self.check_exc();
            it
        };

        let comp_scope_id = self
            .mod_lowerer
            .sema
            .node_scopes
            .get(&range)
            .copied()
            .unwrap_or(self.scope_id);
        let captures = self.collect_captures(comp_scope_id);
        let has_captures = !captures.is_empty();
        let any_async = generators.iter().any(|g| g.is_async);
        let is_lazy_gen = matches!(kind, CompKind::Gen(_));

        if is_lazy_gen || any_async {
            let resume_name = self.mod_lowerer.next_anon_name("genexpr");
            let resume_fn_id = self.mod_lowerer.alloc_func_slot(resume_name.clone());
            let (body_fn, orig_unwind_bb) = {
                let mut sub = FnBuilder::new(
                    self.mod_lowerer,
                    resume_fn_id,
                    resume_name.clone(),
                    comp_scope_id,
                );
                sub.in_coro = true;
                sub.func.param_types.push(IrType::Dyn);
                sub.func.param_names.push(".0".to_owned());
                let iter0_loc = sub.func.new_local(".0", IrType::Dyn, None, true, false);
                let p0 = sub.emit(IrType::Dyn, IrOp::Param(0));
                sub.emit(IrType::Dyn, IrOp::StoreLocal(iter0_loc, p0));
                sub.init_scope_locals(None);

                if is_lazy_gen {
                    sub.lower_comp_generators(generators, 0, iter0_loc, None, kind);
                } else {
                    let acc_init = match kind {
                        CompKind::List(_) | CompKind::Gen(_) => {
                            sub.emit(IrType::Dyn, IrOp::MakeList(Vec::new()))
                        }
                        CompKind::Set(_) => sub.emit(IrType::Dyn, IrOp::MakeSet(Vec::new())),
                        CompKind::Dict(_, _) => sub.emit(IrType::Dyn, IrOp::MakeDict(Vec::new())),
                    };
                    let acc_loc = sub.new_temp_local("acc");
                    sub.emit(IrType::Dyn, IrOp::StoreLocal(acc_loc, acc_init));
                    sub.lower_comp_generators(generators, 0, iter0_loc, Some(acc_loc), kind);
                    let acc = sub.emit(IrType::Dyn, IrOp::LoadLocal(acc_loc));
                    if !sub.is_terminated() {
                        sub.terminate(Terminator::Return(acc));
                    }
                }
                let ubb = sub.unwind_bb;
                (sub.finish(), ubb)
            };

            let split = crate::coro_split::split_coroutine(body_fn, resume_fn_id, orig_unwind_bb);
            self.mod_lowerer.functions[resume_fn_id.index()] = split.resume_fn;

            let mut init_args = Vec::with_capacity(1 + captures.len());
            init_args.push(outer_iter);
            init_args.extend(captures);
            let gen_kind = match (is_lazy_gen, any_async) {
                (true, false) => 0,
                (false, true) => 1,
                (true, true) => 2,
                (false, false) => 0,
            };
            let gen_obj = self.emit(
                IrType::Dyn,
                IrOp::MakeGenerator {
                    resume_func: resume_fn_id,
                    kind: gen_kind,
                    name: "<genexpr>".to_owned(),
                    num_slots: split.num_slots,
                    init_args,
                },
            );
            if !is_lazy_gen {
                // Async list/set/dict comprehension: await the synthesized coroutine immediately!
                return self.lower_await_val(gen_obj);
            }
            return gen_obj;
        }

        let fn_name = self.mod_lowerer.next_anon_name("comp");
        let fn_id = self.mod_lowerer.alloc_func_slot(fn_name.clone());

        let compiled = {
            let mut sub = FnBuilder::new(self.mod_lowerer, fn_id, fn_name.clone(), comp_scope_id);
            sub.func.param_types.push(IrType::Dyn);
            sub.func.param_names.push(".0".to_owned());
            let iter0_loc = sub.func.new_local(".0", IrType::Dyn, None, true, false);
            let p0 = sub.emit(IrType::Dyn, IrOp::Param(0));
            sub.emit(IrType::Dyn, IrOp::StoreLocal(iter0_loc, p0));
            sub.init_scope_locals(None);

            let acc_init = match kind {
                CompKind::List(_) | CompKind::Gen(_) => {
                    sub.emit(IrType::Dyn, IrOp::MakeList(Vec::new()))
                }
                CompKind::Set(_) => sub.emit(IrType::Dyn, IrOp::MakeSet(Vec::new())),
                CompKind::Dict(_, _) => sub.emit(IrType::Dyn, IrOp::MakeDict(Vec::new())),
            };
            let acc_loc = sub.new_temp_local("acc");
            sub.emit(IrType::Dyn, IrOp::StoreLocal(acc_loc, acc_init));

            sub.lower_comp_generators(generators, 0, iter0_loc, Some(acc_loc), kind);

            let acc = sub.emit(IrType::Dyn, IrOp::LoadLocal(acc_loc));
            if !sub.is_terminated() {
                sub.terminate(Terminator::Return(acc));
            }
            sub.finish()
        };
        self.mod_lowerer.functions[fn_id.index()] = compiled;

        let res = if has_captures {
            let comp_fn = self.emit(
                IrType::Dyn,
                IrOp::MakeFunc {
                    func: fn_id,
                    name: fn_name,
                    captures,
                    defaults: Vec::new(),
                    kw_defaults: Vec::new(),
                    param_names: vec![".0".to_owned()],
                    kwonly_count: 0,
                    has_vararg: false,
                    has_kwarg: false,
                },
            );
            self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: comp_fn,
                    args: vec![outer_iter],
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            )
        } else {
            self.emit(
                IrType::Dyn,
                IrOp::CallDirect {
                    func: fn_id,
                    args: vec![outer_iter],
                },
            )
        };
        self.check_exc();
        res
    }

    /// Returns the single positional `stop` argument expression when `generators` is exactly
    /// `for target in range(stop)` (no filters, not async) inside a list comprehension.
    pub(super) fn comprehension_range_stop(
        &self,
        kind: &CompKind<'a>,
        generators: &'a [Comprehension],
    ) -> Option<&'a Expr> {
        if !matches!(kind, CompKind::List(_)) || !self.mod_lowerer.range_unshadowed {
            return None;
        }
        let [gen_] = generators else {
            return None;
        };
        if gen_.is_async || !gen_.ifs.is_empty() {
            return None;
        }
        let Expr::Call(call) = &gen_.iter else {
            return None;
        };
        if !call.keywords.is_empty() || call.args.len() != 1 {
            return None;
        }
        if matches!(
            call.args[0],
            Expr::Starred(_)
                | Expr::FloatLiteral(_)
                | Expr::StringLiteral(_)
                | Expr::BytesLiteral(_)
                | Expr::NoneLiteral(_)
        ) {
            return None;
        }
        let Expr::Name(callee) = &*call.func else {
            return None;
        };
        if self.mod_lowerer.interner.resolve(callee.id) != "range"
            || self.mod_lowerer.sema.classify(self.scope_id, callee.id)
                != VarClassification::GlobalImplicit
        {
            return None;
        }
        Some(&call.args[0])
    }

    /// Lowers `[elt for target in range(stop)]` into a comprehension function whose `.0` parameter is
    /// the evaluated `stop` and whose body is a counted `__range_i_*` loop appending to the accumulator.
    pub(super) fn lower_range_list_comprehension(
        &mut self,
        range: TextRange,
        kind: CompKind<'a>,
        generators: &'a [Comprehension],
        stop_expr: &'a Expr,
    ) -> ValueId {
        let CompKind::List(elt) = kind else {
            return self.emit(IrType::Dyn, IrOp::MakeList(Vec::new()));
        };
        let stop_src = self.lower_expr(stop_expr);

        let comp_scope_id = self
            .mod_lowerer
            .sema
            .node_scopes
            .get(&range)
            .copied()
            .unwrap_or(self.scope_id);
        let captures = self.collect_captures(comp_scope_id);
        let has_captures = !captures.is_empty();

        let fn_name = self.mod_lowerer.next_anon_name("comp");
        let fn_id = self.mod_lowerer.alloc_func_slot(fn_name.clone());

        let compiled = {
            let mut sub = FnBuilder::new(self.mod_lowerer, fn_id, fn_name.clone(), comp_scope_id);
            sub.func.param_types.push(IrType::Dyn);
            sub.func.param_names.push(".0".to_owned());
            let iter0_loc = sub.func.new_local(".0", IrType::Dyn, None, true, false);
            let p0 = sub.emit(IrType::Dyn, IrOp::Param(0));
            sub.emit(IrType::Dyn, IrOp::StoreLocal(iter0_loc, p0));
            sub.init_scope_locals(None);

            let cur_loc = sub.new_temp_local("range_i");
            let stop_loc = sub.new_temp_local("range_stop");
            let raw_loc = sub.new_temp_local("range_raw");

            let head_bb = sub.new_block();
            let body_bb = sub.new_block();
            let exit_bb = sub.new_block();
            let int_bb = sub.new_block();
            let conv_bb = sub.new_block();
            let join_bb = sub.new_block();

            // Plain ints feed the counted loop directly; any other `stop` goes through the real
            // `range(stop)` (raising its TypeError for non-int values) before the counted loop runs.
            let raw_stop = sub.emit(IrType::Dyn, IrOp::LoadLocal(iter0_loc));
            let is_int = sub.emit(IrType::Bool, IrOp::IsInt(raw_stop));
            sub.terminate(Terminator::branch(is_int, int_bb, conv_bb));

            sub.cur_bb = int_bb;
            let int_stop = sub.emit(IrType::Dyn, IrOp::LoadLocal(iter0_loc));
            sub.emit(IrType::Dyn, IrOp::StoreLocal(raw_loc, int_stop));
            sub.terminate(Terminator::jump(join_bb));

            sub.cur_bb = conv_bb;
            let range_fn = sub.emit(IrType::Dyn, IrOp::LoadGlobal("range".to_owned()));
            sub.check_exc();
            let conv_arg = sub.emit(IrType::Dyn, IrOp::LoadLocal(iter0_loc));
            let _rng = sub.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: range_fn,
                    args: vec![conv_arg],
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            sub.check_exc();
            // `range(stop)` succeeded, so `stop` is an int-like value (`bool`/`int`); `stop + 0`
            // normalizes `bool` to `int` for the counted loop.
            let zero_v = sub.emit_boxed_int(0);
            let norm_arg = sub.emit(IrType::Dyn, IrOp::LoadLocal(iter0_loc));
            let n_val = sub.emit(
                IrType::Dyn,
                IrOp::DynBinOp(BinOpKind::Add, norm_arg, zero_v),
            );
            sub.check_exc();
            sub.emit(IrType::Dyn, IrOp::StoreLocal(raw_loc, n_val));
            sub.terminate(Terminator::jump(join_bb));

            // Join block mirrors `try_lower_for_range`'s pre-header shape (accumulator, `range_i = 0`,
            // `range_stop`) so Phase 16 `fuse_list_comprehensions` can pattern-match it.
            sub.cur_bb = join_bb;
            let acc_init = sub.emit(IrType::Dyn, IrOp::MakeList(Vec::new()));
            let acc_loc = sub.new_temp_local("acc");
            sub.emit(IrType::Dyn, IrOp::StoreLocal(acc_loc, acc_init));
            let start_v = sub.emit_boxed_int(0);
            sub.emit(IrType::Dyn, IrOp::StoreLocal(cur_loc, start_v));
            let stop_v = sub.emit(IrType::Dyn, IrOp::LoadLocal(raw_loc));
            sub.emit(IrType::Dyn, IrOp::StoreLocal(stop_loc, stop_v));
            sub.terminate(Terminator::jump(head_bb));

            sub.cur_bb = head_bb;
            let cur = sub.emit(IrType::Dyn, IrOp::LoadLocal(cur_loc));
            let stop = sub.emit(IrType::Dyn, IrOp::LoadLocal(stop_loc));
            let cmp_dyn = sub.emit(IrType::Dyn, IrOp::DynCmp(CmpKind::Lt, cur, stop));
            sub.check_exc();
            let cond = sub.emit(IrType::Bool, IrOp::DynTruthy(cmp_dyn));
            sub.terminate(Terminator::Branch {
                cond,
                then_bb: body_bb,
                else_bb: exit_bb,
                then_args: Vec::new(),
                else_args: Vec::new(),
            });

            sub.cur_bb = body_bb;
            let cur_body = sub.emit(IrType::Dyn, IrOp::LoadLocal(cur_loc));
            sub.lower_assign_target(&generators[0].target, cur_body);
            let acc = sub.emit(IrType::Dyn, IrOp::LoadLocal(acc_loc));
            let v = sub.lower_expr(elt);
            sub.emit(IrType::Dyn, IrOp::ListAppend(acc, v));
            let cur2 = sub.emit(IrType::Dyn, IrOp::LoadLocal(cur_loc));
            let one = sub.emit_boxed_int(1);
            let next = sub.emit(IrType::Dyn, IrOp::DynBinOp(BinOpKind::Add, cur2, one));
            sub.check_exc();
            sub.emit(IrType::Dyn, IrOp::StoreLocal(cur_loc, next));
            sub.terminate(Terminator::jump(head_bb));

            sub.cur_bb = exit_bb;
            let acc_out = sub.emit(IrType::Dyn, IrOp::LoadLocal(acc_loc));
            if !sub.is_terminated() {
                sub.terminate(Terminator::Return(acc_out));
            }
            sub.finish()
        };
        self.mod_lowerer.functions[fn_id.index()] = compiled;

        let res = if has_captures {
            let comp_fn = self.emit(
                IrType::Dyn,
                IrOp::MakeFunc {
                    func: fn_id,
                    name: fn_name,
                    captures,
                    defaults: Vec::new(),
                    kw_defaults: Vec::new(),
                    param_names: vec![".0".to_owned()],
                    kwonly_count: 0,
                    has_vararg: false,
                    has_kwarg: false,
                },
            );
            self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: comp_fn,
                    args: vec![stop_src],
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            )
        } else {
            self.emit(
                IrType::Dyn,
                IrOp::CallDirect {
                    func: fn_id,
                    args: vec![stop_src],
                },
            )
        };
        self.check_exc();
        res
    }

    pub(super) fn lower_comp_generators(
        &mut self,
        generators: &'a [Comprehension],
        idx: usize,
        iter0_loc: LocalId,
        acc_loc: Option<LocalId>,
        kind: CompKind<'a>,
    ) {
        if idx >= generators.len() {
            match kind {
                CompKind::Gen(elt) => {
                    let v = self.lower_expr(elt);
                    let exc_target = self.active_exc_target();
                    let _ = self.emit(
                        IrType::Dyn,
                        IrOp::GenSuspend {
                            value: v,
                            exc_target,
                            is_await: false,
                        },
                    );
                }
                CompKind::List(elt) => {
                    if let Some(loc) = acc_loc {
                        let acc = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                        let v = self.lower_expr(elt);
                        self.emit(IrType::Dyn, IrOp::ListAppend(acc, v));
                    }
                }
                CompKind::Set(elt) => {
                    if let Some(loc) = acc_loc {
                        let acc = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                        let v = self.lower_expr(elt);
                        self.emit(IrType::Dyn, IrOp::SetAdd(acc, v));
                        self.check_exc();
                    }
                }
                CompKind::Dict(k, v) => {
                    if let Some(loc) = acc_loc {
                        let acc = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                        let kv = self.lower_expr(k);
                        let vv = self.lower_expr(v);
                        self.emit(IrType::Dyn, IrOp::DictSet(acc, kv, vv));
                        self.check_exc();
                    }
                }
            }
            return;
        }

        let comp = &generators[idx];
        let it_loc = if idx == 0 {
            iter0_loc
        } else {
            let src = self.lower_expr(&comp.iter);
            let it = if comp.is_async {
                let aiter_fn = self.emit(IrType::Dyn, IrOp::GetAttr(src, "__aiter__".to_owned()));
                self.check_exc();
                let a = self.emit(
                    IrType::Dyn,
                    IrOp::CallDyn {
                        callee: aiter_fn,
                        args: Vec::new(),
                        kw_names: Vec::new(),
                        kw_vals: Vec::new(),
                    },
                );
                self.check_exc();
                a
            } else {
                let i = self.emit(IrType::Dyn, IrOp::GetIter(src));
                self.check_exc();
                i
            };
            let loc = self.new_temp_local("comp_it");
            self.emit(IrType::Dyn, IrOp::StoreLocal(loc, it));
            loc
        };

        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let exit_bb = self.new_block();
        self.terminate(Terminator::jump(head_bb));

        if comp.is_async {
            let catch_stop_bb = self.new_block();
            let reraise_bb = self.new_block();
            let item_loc = self.new_temp_local("comp_aitem");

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
            let item = self.lower_await_val(aw);
            self.exc_stack.pop();
            self.emit(IrType::Dyn, IrOp::StoreLocal(item_loc, item));
            if !self.is_terminated() {
                self.terminate(Terminator::jump(body_bb));
            }

            self.cur_bb = catch_stop_bb;
            let saved = self.emit(IrType::Dyn, IrOp::GetExc);
            let exc_loc = self.new_temp_local("comp_aexc");
            self.emit(IrType::Dyn, IrOp::StoreLocal(exc_loc, saved));
            self.emit(IrType::Dyn, IrOp::ClearExc);
            let stop_cls = self.emit(
                IrType::Dyn,
                IrOp::LoadGlobal("StopAsyncIteration".to_owned()),
            );
            let cur_e = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
            let is_stop = self.emit(IrType::Bool, IrOp::ExcMatches(cur_e, stop_cls));
            self.terminate(Terminator::branch(is_stop, exit_bb, reraise_bb));

            self.cur_bb = reraise_bb;
            let orig_e = self.emit(IrType::Dyn, IrOp::LoadLocal(exc_loc));
            self.emit(IrType::Dyn, IrOp::Raise(Some(orig_e)));
            let outer = self.active_exc_target();
            self.terminate(Terminator::jump(outer));

            self.cur_bb = body_bb;
            let cur_item = self.emit(IrType::Dyn, IrOp::LoadLocal(item_loc));
            self.lower_assign_target(&comp.target, cur_item);
        } else {
            self.cur_bb = head_bb;
            let it = self.emit(IrType::Dyn, IrOp::LoadLocal(it_loc));
            let item = self.emit(IrType::Dyn, IrOp::IterNext(it));
            self.check_exc();
            let stop = self.emit(IrType::Bool, IrOp::IsStopIter(item));
            self.terminate(Terminator::branch(stop, exit_bb, body_bb));

            self.cur_bb = body_bb;
            self.lower_assign_target(&comp.target, item);
        }

        for cond_expr in &comp.ifs {
            let cv = self.lower_expr(cond_expr);
            let ok = self.emit(IrType::Bool, IrOp::DynTruthy(cv));
            let pass_bb = self.new_block();
            self.terminate(Terminator::branch(ok, pass_bb, head_bb));
            self.cur_bb = pass_bb;
        }

        self.lower_comp_generators(generators, idx + 1, iter0_loc, acc_loc, kind);
        if !self.is_terminated() {
            self.terminate(Terminator::jump(head_bb));
        }

        self.cur_bb = exit_bb;
    }
}

#[derive(Copy, Clone)]
pub(super) enum CompKind<'a> {
    List(&'a Expr),
    Set(&'a Expr),
    Dict(&'a Expr, &'a Expr),
    Gen(&'a Expr),
}
