//! Expression lowering, `await`/`yield from` delegation loops, and sequence literals.

use pyc_ast::{BoolOp, Expr, IntValue, UnaryOp};

use crate::ir::{IrOp, IrType, Terminator, ValueId};

use super::builder::FnBuilder;
use super::comp::CompKind;
use super::prescan::{map_binop, map_cmp, map_unaryop};

impl<'m, 'a> FnBuilder<'m, 'a> {
    pub(super) fn lower_expr(&mut self, expr: &'a Expr) -> ValueId {
        match expr {
            Expr::NoneLiteral(_) | Expr::EllipsisLiteral(_) | Expr::Error(_) => self.emit_none(),
            Expr::BoolLiteral(b) => self.emit_boxed_bool(b.value),
            Expr::IntLiteral(i) => match &i.value {
                IntValue::Small(n) => {
                    if let Ok(signed) = i64::try_from(*n) {
                        self.emit_boxed_int(signed)
                    } else {
                        self.emit(IrType::Dyn, IrOp::ConstBigInt(n.to_string()))
                    }
                }
                IntValue::Big(big) => self.emit(IrType::Dyn, IrOp::ConstBigInt(big.to_string())),
            },
            Expr::FloatLiteral(f) => self.emit_boxed_float(f.value),
            Expr::ComplexLiteral(c) => self.emit(IrType::Dyn, IrOp::ConstComplex(c.imag)),
            Expr::StringLiteral(s) => {
                let text = match s.value.as_utf8() {
                    Some(u) => u.to_owned(),
                    None => String::from_utf8_lossy(s.value.as_raw_bytes()).into_owned(),
                };
                self.emit(IrType::Dyn, IrOp::ConstStr(text))
            }
            Expr::BytesLiteral(b) => self.emit(IrType::Dyn, IrOp::ConstBytes(b.value.to_vec())),
            Expr::Name(n) => {
                if self.mod_lowerer.interner.resolve(n.id) == "__debug__" {
                    let b = self.emit(
                        IrType::Bool,
                        IrOp::ConstBool(self.mod_lowerer.optimize_level == 0),
                    );
                    self.emit(IrType::Dyn, IrOp::BoxBool(b))
                } else {
                    self.load_symbol(n.id)
                }
            }
            Expr::BinOp(b) => {
                let lhs = self.lower_expr(&b.left);
                let rhs = self.lower_expr(&b.right);
                let res = self.emit(IrType::Dyn, IrOp::DynBinOp(map_binop(b.op), lhs, rhs));
                self.check_exc();
                res
            }
            Expr::UnaryOp(u) => {
                // Fold negative integer literals cleanly (`-1` -> `ConstInt(-1)`)!
                if u.op == UnaryOp::USub
                    && let Expr::IntLiteral(i) = &*u.operand
                    && let IntValue::Small(n) = &i.value
                {
                    if *n == (i64::MAX as u64) + 1 {
                        return self.emit_boxed_int(i64::MIN);
                    }
                    if let Ok(signed) = i64::try_from(*n) {
                        return self.emit_boxed_int(-signed);
                    }
                }
                let opnd = self.lower_expr(&u.operand);
                let res = self.emit(IrType::Dyn, IrOp::DynUnaryOp(map_unaryop(u.op), opnd));
                self.check_exc();
                res
            }
            Expr::BoolOp(b) => {
                if b.values.is_empty() {
                    return self.emit_none();
                }
                let res_loc = self.new_temp_local("boolop");
                let merge_bb = self.new_block();
                let is_and = b.op == BoolOp::And;

                for (idx, val_expr) in b.values.iter().enumerate() {
                    let v = self.lower_expr(val_expr);
                    self.emit(IrType::Dyn, IrOp::StoreLocal(res_loc, v));
                    if idx + 1 < b.values.len() {
                        let truthy = self.emit(IrType::Bool, IrOp::DynTruthy(v));
                        let next_bb = self.new_block();
                        if is_and {
                            self.terminate(Terminator::branch(truthy, next_bb, merge_bb));
                        } else {
                            self.terminate(Terminator::branch(truthy, merge_bb, next_bb));
                        }
                        self.cur_bb = next_bb;
                    } else {
                        self.terminate(Terminator::jump(merge_bb));
                    }
                }

                self.cur_bb = merge_bb;
                self.emit(IrType::Dyn, IrOp::LoadLocal(res_loc))
            }
            Expr::Compare(c) => {
                if c.ops.len() == 1 && c.comparators.len() == 1 {
                    let lhs = self.lower_expr(&c.left);
                    let rhs = self.lower_expr(&c.comparators[0]);
                    let res = self.emit(IrType::Dyn, IrOp::DynCmp(map_cmp(c.ops[0]), lhs, rhs));
                    self.check_exc();
                    return res;
                }
                // Chained comparison: `a < b < c` evaluates each middle operand ONCE and short-circuits!
                let res_loc = self.new_temp_local("cmp");
                let false_v = self.emit_boxed_bool(false);
                self.emit(IrType::Dyn, IrOp::StoreLocal(res_loc, false_v));
                let merge_bb = self.new_block();

                let mut prev = self.lower_expr(&c.left);
                for (idx, (&op, comp_expr)) in c.ops.iter().zip(c.comparators.iter()).enumerate() {
                    let rhs = self.lower_expr(comp_expr);
                    let cmp_v = self.emit(IrType::Dyn, IrOp::DynCmp(map_cmp(op), prev, rhs));
                    self.check_exc();
                    self.emit(IrType::Dyn, IrOp::StoreLocal(res_loc, cmp_v));
                    if idx + 1 < c.ops.len() {
                        let ok = self.emit(IrType::Bool, IrOp::DynTruthy(cmp_v));
                        let next_bb = self.new_block();
                        self.terminate(Terminator::branch(ok, next_bb, merge_bb));
                        self.cur_bb = next_bb;
                        prev = rhs;
                    } else {
                        self.terminate(Terminator::jump(merge_bb));
                    }
                }

                self.cur_bb = merge_bb;
                self.emit(IrType::Dyn, IrOp::LoadLocal(res_loc))
            }
            Expr::IfExp(i) => {
                let res_loc = self.new_temp_local("ifexp");
                let test_v = self.lower_expr(&i.test);
                let cond = self.emit(IrType::Bool, IrOp::DynTruthy(test_v));
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let merge_bb = self.new_block();
                self.terminate(Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                });

                self.cur_bb = then_bb;
                let tv = self.lower_expr(&i.body);
                self.emit(IrType::Dyn, IrOp::StoreLocal(res_loc, tv));
                if !self.is_terminated() {
                    self.terminate(Terminator::jump(merge_bb));
                }

                self.cur_bb = else_bb;
                let ev = self.lower_expr(&i.orelse);
                self.emit(IrType::Dyn, IrOp::StoreLocal(res_loc, ev));
                if !self.is_terminated() {
                    self.terminate(Terminator::jump(merge_bb));
                }

                self.cur_bb = merge_bb;
                self.emit(IrType::Dyn, IrOp::LoadLocal(res_loc))
            }
            Expr::NamedExpr(ne) => {
                let val = self.lower_expr(&ne.value);
                self.lower_assign_target(&ne.target, val);
                val
            }
            Expr::Lambda(lam) => {
                let mut defaults = Vec::with_capacity(lam.args.defaults.len());
                for d in &lam.args.defaults {
                    defaults.push(self.lower_expr(d));
                }
                let mut kw_defaults = Vec::new();
                for (kw_arg, kw_def) in lam.args.kwonlyargs.iter().zip(lam.args.kw_defaults.iter())
                {
                    if let Some(expr) = kw_def {
                        let v = self.lower_expr(expr);
                        let name = self.mod_lowerer.interner.resolve(kw_arg.arg).to_owned();
                        kw_defaults.push((name, v));
                    }
                }
                let lam_scope_id = self
                    .mod_lowerer
                    .sema
                    .node_scopes
                    .get(&lam.range)
                    .copied()
                    .unwrap_or(self.scope_id);
                let captures = self.collect_captures(lam_scope_id);
                let fn_name = self.mod_lowerer.next_anon_name("lambda");
                let fn_id = self.mod_lowerer.alloc_func_slot(fn_name.clone());

                let compiled = {
                    let mut sub =
                        FnBuilder::new(self.mod_lowerer, fn_id, fn_name.clone(), lam_scope_id);
                    sub.init_scope_locals(Some(&lam.args));
                    let ret = sub.lower_expr(&lam.body);
                    if !sub.is_terminated() {
                        sub.terminate(Terminator::Return(ret));
                    }
                    sub.finish()
                };
                let param_names = compiled.param_names.clone();
                let kwonly_count = compiled.kwonly_count;
                let has_vararg = compiled.has_vararg;
                let has_kwarg = compiled.has_kwarg;
                self.mod_lowerer.functions[fn_id.index()] = compiled;

                self.emit(
                    IrType::Dyn,
                    IrOp::MakeFunc {
                        func: fn_id,
                        name: fn_name,
                        captures,
                        defaults,
                        kw_defaults,
                        param_names,
                        kwonly_count,
                        has_vararg,
                        has_kwarg,
                    },
                )
            }
            Expr::Call(call) => self.lower_call(call),
            Expr::Attribute(a) => {
                let obj = self.lower_expr(&a.value);
                let attr = self.mod_lowerer.interner.resolve(a.attr).to_owned();
                let res = self.emit(IrType::Dyn, IrOp::GetAttr(obj, attr));
                self.check_exc();
                res
            }
            Expr::Subscript(s) => {
                let obj = self.lower_expr(&s.value);
                let idx = self.lower_expr(&s.slice);
                let res = self.emit(IrType::Dyn, IrOp::GetItem(obj, idx));
                self.check_exc();
                res
            }
            Expr::Slice(s) => {
                let lo = match &s.lower {
                    Some(e) => self.lower_expr(e),
                    None => self.emit_none(),
                };
                let hi = match &s.upper {
                    Some(e) => self.lower_expr(e),
                    None => self.emit_none(),
                };
                let st = match &s.step {
                    Some(e) => self.lower_expr(e),
                    None => self.emit_none(),
                };
                self.emit(IrType::Dyn, IrOp::MakeSlice(lo, hi, st))
            }
            Expr::List(l) => self.lower_sequence_literal(&l.elts, false),
            Expr::Tuple(t) => self.lower_sequence_literal(&t.elts, true),
            Expr::Set(s) => {
                let has_star = s.elts.iter().any(|e| matches!(e, Expr::Starred(_)));
                if !has_star {
                    let mut vals = Vec::with_capacity(s.elts.len());
                    for e in &s.elts {
                        vals.push(self.lower_expr(e));
                    }
                    self.emit(IrType::Dyn, IrOp::MakeSet(vals))
                } else {
                    let set = self.emit(IrType::Dyn, IrOp::MakeSet(Vec::new()));
                    for e in &s.elts {
                        if let Expr::Starred(st) = e {
                            let v = self.lower_expr(&st.value);
                            self.emit(IrType::Dyn, IrOp::SetUpdate(set, v));
                            self.check_exc();
                        } else {
                            let v = self.lower_expr(e);
                            self.emit(IrType::Dyn, IrOp::SetAdd(set, v));
                            self.check_exc();
                        }
                    }
                    set
                }
            }
            Expr::Dict(d) => {
                let has_unpack = d.keys.iter().any(Option::is_none);
                if !has_unpack {
                    let mut pairs = Vec::with_capacity(d.keys.len());
                    for (k_opt, v_expr) in d.keys.iter().zip(d.values.iter()) {
                        if let Some(k_expr) = k_opt {
                            let k = self.lower_expr(k_expr);
                            let v = self.lower_expr(v_expr);
                            pairs.push((k, v));
                        }
                    }
                    self.emit(IrType::Dyn, IrOp::MakeDict(pairs))
                } else {
                    let dict = self.emit(IrType::Dyn, IrOp::MakeDict(Vec::new()));
                    for (k_opt, v_expr) in d.keys.iter().zip(d.values.iter()) {
                        if let Some(k_expr) = k_opt {
                            let k = self.lower_expr(k_expr);
                            let v = self.lower_expr(v_expr);
                            self.emit(IrType::Dyn, IrOp::DictSet(dict, k, v));
                            self.check_exc();
                        } else {
                            let v = self.lower_expr(v_expr);
                            self.emit(IrType::Dyn, IrOp::DictUpdate(dict, v));
                            self.check_exc();
                        }
                    }
                    dict
                }
            }
            Expr::ListComp(c) => {
                self.lower_comprehension(c.range, CompKind::List(&c.elt), &c.generators)
            }
            Expr::SetComp(c) => {
                self.lower_comprehension(c.range, CompKind::Set(&c.elt), &c.generators)
            }
            Expr::DictComp(c) => {
                self.lower_comprehension(c.range, CompKind::Dict(&c.key, &c.value), &c.generators)
            }
            Expr::GeneratorExp(c) => {
                self.lower_comprehension(c.range, CompKind::Gen(&c.elt), &c.generators)
            }
            Expr::JoinedStr(js) => {
                let mut parts = Vec::with_capacity(js.values.len());
                for part in &js.values {
                    parts.push(self.lower_expr(part));
                }
                self.emit(IrType::Dyn, IrOp::StrConcat(parts))
            }
            Expr::FormattedValue(fv) => {
                let val = self.lower_expr(&fv.value);
                let spec = match &fv.format_spec {
                    Some(sp) => self.lower_expr(sp),
                    None => self.emit(IrType::Dyn, IrOp::ConstStr(String::new())),
                };
                let res = self.emit(
                    IrType::Dyn,
                    IrOp::FormatValue {
                        value: val,
                        conversion: fv.conversion.as_i8(),
                        spec,
                    },
                );
                self.check_exc();
                res
            }
            Expr::TemplateStr(ts) => {
                let mut parts = Vec::with_capacity(ts.values.len());
                for part in &ts.values {
                    parts.push(self.lower_expr(part));
                }
                self.emit(IrType::Dyn, IrOp::MakeTuple(parts))
            }
            Expr::Interpolation(ip) => {
                let val = self.lower_expr(&ip.value);
                let spec = match &ip.format_spec {
                    Some(sp) => self.lower_expr(sp),
                    None => self.emit(IrType::Dyn, IrOp::ConstStr(String::new())),
                };
                self.emit(
                    IrType::Dyn,
                    IrOp::FormatValue {
                        value: val,
                        conversion: ip.conversion.as_i8(),
                        spec,
                    },
                )
            }
            Expr::Starred(s) => self.lower_expr(&s.value),
            Expr::Await(a) => {
                let aw = self.lower_expr(&a.value);
                self.lower_await_val(aw)
            }
            Expr::Yield(y) => {
                let yielded = match &y.value {
                    Some(v) => self.lower_expr(v),
                    None => self.emit_none(),
                };
                if self.in_coro {
                    let exc_target = self.active_exc_target();
                    self.emit(
                        IrType::Dyn,
                        IrOp::GenSuspend {
                            value: yielded,
                            exc_target,
                            is_await: false,
                        },
                    )
                } else {
                    yielded
                }
            }
            Expr::YieldFrom(yf) => {
                let src = self.lower_expr(&yf.value);
                if self.in_coro {
                    let sub_iter = self.emit(IrType::Dyn, IrOp::GetIter(src));
                    self.check_exc();
                    self.lower_delegate_loop(sub_iter, false)
                } else {
                    src
                }
            }
        }
    }

    pub(super) fn lower_await_val(&mut self, val: ValueId) -> ValueId {
        if !self.in_coro {
            return val;
        }
        let sub_iter = self.emit(IrType::Dyn, IrOp::GetAwaitable(val));
        self.check_exc();
        self.lower_delegate_loop(sub_iter, true)
    }

    /// Lowers PEP 380 `yield from` and PEP 492 `await` sub-iterator delegation loops.
    pub(super) fn lower_delegate_loop(&mut self, sub_iter: ValueId, is_await: bool) -> ValueId {
        let sub_loc = self.new_temp_local("subiter");
        let sent_loc = self.new_temp_local("subsent");
        let res_loc = self.new_temp_local("subres");
        self.emit(IrType::Dyn, IrOp::StoreLocal(sub_loc, sub_iter));
        let none_v = self.emit_none();
        self.emit(IrType::Dyn, IrOp::StoreLocal(sent_loc, none_v));

        let loop_bb = self.new_block();
        let yield_bb = self.new_block();
        let done_bb = self.new_block();
        let after_bb = self.new_block();

        self.terminate(Terminator::jump(loop_bb));

        self.cur_bb = loop_bb;
        let sub = self.emit(IrType::Dyn, IrOp::LoadLocal(sub_loc));
        let sent = self.emit(IrType::Dyn, IrOp::LoadLocal(sent_loc));
        let val = self.emit(IrType::Dyn, IrOp::SubIterSend(sub, sent));
        self.check_exc();
        let is_stop = self.emit(IrType::Bool, IrOp::IsStopIter(val));
        self.terminate(Terminator::branch(is_stop, done_bb, yield_bb));

        self.cur_bb = yield_bb;
        // Forwarding `.throw()`/`.close()` directly into `loop_bb` lets `SubIterSend` see
        // the pending exception and forward it to `sub.throw()`/`sub.close()` per PEP 380!
        let next_sent = self.emit(
            IrType::Dyn,
            IrOp::GenSuspend {
                value: val,
                exc_target: loop_bb,
                is_await,
            },
        );
        self.emit(IrType::Dyn, IrOp::StoreLocal(sent_loc, next_sent));
        self.terminate(Terminator::jump(loop_bb));

        self.cur_bb = done_bb;
        let ret = self.emit(IrType::Dyn, IrOp::LastStopValue);
        self.emit(IrType::Dyn, IrOp::StoreLocal(res_loc, ret));
        self.terminate(Terminator::jump(after_bb));

        self.cur_bb = after_bb;
        self.emit(IrType::Dyn, IrOp::LoadLocal(res_loc))
    }

    pub(super) fn lower_sequence_literal(&mut self, elts: &'a [Expr], is_tuple: bool) -> ValueId {
        let has_star = elts.iter().any(|e| matches!(e, Expr::Starred(_)));
        if !has_star {
            let mut vals = Vec::with_capacity(elts.len());
            for e in elts {
                vals.push(self.lower_expr(e));
            }
            if is_tuple {
                self.emit(IrType::Dyn, IrOp::MakeTuple(vals))
            } else {
                self.emit(IrType::Dyn, IrOp::MakeList(vals))
            }
        } else {
            let list = self.emit(IrType::Dyn, IrOp::MakeList(Vec::new()));
            for e in elts {
                if let Expr::Starred(st) = e {
                    let v = self.lower_expr(&st.value);
                    self.emit(IrType::Dyn, IrOp::ListExtend(list, v));
                    self.check_exc();
                } else {
                    let v = self.lower_expr(e);
                    self.emit(IrType::Dyn, IrOp::ListAppend(list, v));
                }
            }
            if is_tuple {
                let tuple_fn = self.emit(IrType::Dyn, IrOp::LoadGlobal("tuple".to_owned()));
                let res = self.emit(
                    IrType::Dyn,
                    IrOp::CallDyn {
                        callee: tuple_fn,
                        args: vec![list],
                        kw_names: Vec::new(),
                        kw_vals: Vec::new(),
                    },
                );
                self.check_exc();
                res
            } else {
                list
            }
        }
    }
}
