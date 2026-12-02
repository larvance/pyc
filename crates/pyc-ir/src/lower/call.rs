//! Call lowering, `sum(range/genexpr)` fast lowering, and direct native C/C++ stub FFI calls.

use pyc_ast::Expr;
use pyc_sema::VarClassification;
use pyc_source::SymbolId;

use crate::ir::{BinOpKind, CmpKind, IrOp, IrType, NativeTy, Terminator, ValueId};
use crate::native_stub::parse_native_signature;

use super::builder::FnBuilder;
use super::prescan::{eval_const_i64, expr_has_nested_scope_or_yield};

impl<'m, 'a> FnBuilder<'m, 'a> {
    pub(super) fn try_lower_sum_range_genexpr(
        &mut self,
        call: &'a pyc_ast::ExprCall,
    ) -> Option<ValueId> {
        if !self.mod_lowerer.sum_unshadowed
            || !self.mod_lowerer.range_unshadowed
            || !call.keywords.is_empty()
            || call.args.len() != 1
        {
            return None;
        }
        let Expr::Name(sum_name) = &*call.func else {
            return None;
        };
        if self.mod_lowerer.interner.resolve(sum_name.id) != "sum"
            || self.mod_lowerer.sema.classify(self.scope_id, sum_name.id)
                != VarClassification::GlobalImplicit
        {
            return None;
        }
        let Expr::GeneratorExp(gexp) = &call.args[0] else {
            return None;
        };
        if gexp.generators.len() != 1 {
            return None;
        }
        let comp = &gexp.generators[0];
        if comp.is_async {
            return None;
        }
        let Expr::Name(target_name) = &comp.target else {
            return None;
        };
        if expr_has_nested_scope_or_yield(&gexp.elt)
            || comp.ifs.iter().any(expr_has_nested_scope_or_yield)
        {
            return None;
        }
        let Expr::Call(rcall) = &comp.iter else {
            return None;
        };
        if !rcall.keywords.is_empty() || rcall.args.is_empty() || rcall.args.len() > 3 {
            return None;
        }
        if rcall.args.iter().any(|a| {
            matches!(
                a,
                Expr::Starred(_)
                    | Expr::FloatLiteral(_)
                    | Expr::StringLiteral(_)
                    | Expr::BytesLiteral(_)
                    | Expr::NoneLiteral(_)
            )
        }) {
            return None;
        }
        let Expr::Name(rname) = &*rcall.func else {
            return None;
        };
        if self.mod_lowerer.interner.resolve(rname.id) != "range"
            || self.mod_lowerer.sema.classify(self.scope_id, rname.id)
                != VarClassification::GlobalImplicit
        {
            return None;
        }
        let step_const: i64 = if rcall.args.len() == 3 {
            let k = eval_const_i64(&rcall.args[2])?;
            if k == 0 {
                return None;
            }
            k
        } else {
            1
        };

        let (start_v, stop_v) = if rcall.args.len() == 1 {
            (self.emit_boxed_int(0), self.lower_expr(&rcall.args[0]))
        } else {
            (
                self.lower_expr(&rcall.args[0]),
                self.lower_expr(&rcall.args[1]),
            )
        };

        let cur_loc = self.new_temp_local("sum_i");
        let stop_loc = self.new_temp_local("sum_stop");
        self.emit(IrType::Dyn, IrOp::StoreLocal(cur_loc, start_v));
        self.emit(IrType::Dyn, IrOp::StoreLocal(stop_loc, stop_v));
        let acc = self.emit(IrType::Int64, IrOp::SumInit);

        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let step_bb = self.new_block();
        let exit_bb = self.new_block();

        self.terminate(Terminator::jump(head_bb));

        self.cur_bb = head_bb;
        let cur = self.emit(IrType::Dyn, IrOp::LoadLocal(cur_loc));
        let stop = self.emit(IrType::Dyn, IrOp::LoadLocal(stop_loc));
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
            else_bb: exit_bb,
            then_args: Vec::new(),
            else_args: Vec::new(),
        });

        self.cur_bb = body_bb;
        let prev_var = self.inline_loop_vars.insert(target_name.id, cur_loc);
        for cond_expr in &comp.ifs {
            let cv = self.lower_expr(cond_expr);
            let truth = self.emit(IrType::Bool, IrOp::DynTruthy(cv));
            let pass_bb = self.new_block();
            self.terminate(Terminator::branch(truth, pass_bb, step_bb));
            self.cur_bb = pass_bb;
        }
        let elem = self.lower_expr(&gexp.elt);
        if let Some(old) = prev_var {
            self.inline_loop_vars.insert(target_name.id, old);
        } else {
            self.inline_loop_vars.remove(&target_name.id);
        }
        self.emit(IrType::Dyn, IrOp::SumAddDyn(acc, elem));
        self.check_exc();
        if !self.is_terminated() {
            self.terminate(Terminator::jump(step_bb));
        }

        self.cur_bb = step_bb;
        let cur2 = self.emit(IrType::Dyn, IrOp::LoadLocal(cur_loc));
        let step_v = self.emit_boxed_int(step_const);
        let next = self.emit(IrType::Dyn, IrOp::DynBinOp(BinOpKind::Add, cur2, step_v));
        self.emit(IrType::Dyn, IrOp::StoreLocal(cur_loc, next));
        self.terminate(Terminator::jump(head_bb));

        self.cur_bb = exit_bb;
        Some(self.emit(IrType::Dyn, IrOp::SumFinish(acc)))
    }

    /// Phase 17: lowers the `pyc-bindgen` intrinsic
    /// `__pyc_native__("lib", "symbol", "i32,f64,buf_f64->f64", arg0, arg1, ...)` into a direct
    /// zero-`PyObject` [`IrOp::CallNative`] (boxed back into a `Dyn` result for the surrounding code;
    /// Phase 4 unboxing removes the box whenever the consumer is scalar-typed).
    pub(super) fn try_lower_native_call(&mut self, call: &'a pyc_ast::ExprCall) -> Option<ValueId> {
        let Expr::Name(callee) = &*call.func else {
            return None;
        };
        if self.mod_lowerer.interner.resolve(callee.id) != "__pyc_native__"
            || !call.keywords.is_empty()
            || call.args.len() < 3
            || call.args.iter().any(|a| matches!(a, Expr::Starred(_)))
        {
            return None;
        }
        let lit = |e: &Expr| -> Option<String> {
            let Expr::StringLiteral(s) = e else {
                return None;
            };
            Some(match s.value.as_utf8() {
                Some(u) => u.to_owned(),
                None => String::from_utf8_lossy(s.value.as_raw_bytes()).into_owned(),
            })
        };
        let lib = lit(&call.args[0])?;
        let sym = lit(&call.args[1])?;
        let sig = lit(&call.args[2])?;
        let (params, ret) = parse_native_signature(&sig)?;
        if params.len() != call.args.len() - 3 {
            return None;
        }
        let mut arg_vals = Vec::with_capacity(params.len());
        for a in &call.args[3..] {
            arg_vals.push(self.lower_expr(a));
        }
        Some(self.emit_native_call(lib, sym, params, ret, arg_vals))
    }

    /// Emits a [`IrOp::CallNative`] and boxes scalar results back into `Dyn` for the surrounding
    /// code (Phase 4 unboxing removes the box whenever the consumer is scalar-typed).
    pub(super) fn emit_native_call(
        &mut self,
        lib: String,
        sym: String,
        params: Vec<NativeTy>,
        ret: NativeTy,
        args: Vec<ValueId>,
    ) -> ValueId {
        let res_ty = ret.result_ir_type();
        let res = self.emit(
            res_ty,
            IrOp::CallNative {
                lib,
                sym,
                params,
                ret,
                args,
            },
        );
        self.check_exc();
        match res_ty {
            IrType::Int64 => self.emit(IrType::Dyn, IrOp::BoxInt(res)),
            IrType::Float64 => self.emit(IrType::Dyn, IrOp::BoxFloat(res)),
            IrType::Bool => self.emit(IrType::Dyn, IrOp::BoxBool(res)),
            _ => res,
        }
    }

    /// Lowers a call to an imported native stub (`mathlib.add_mul(x, y)`, a `from`-imported
    /// `add_mul(x, y)`, or a `pyc-bindgen --c++` native class method `obj.eval_kernel(x)`)
    /// directly to an unboxed native call when the project stub table proves the callee is a pure
    /// forwarding wrapper.
    pub(super) fn try_lower_native_stub_call(
        &mut self,
        call: &'a pyc_ast::ExprCall,
    ) -> Option<ValueId> {
        if self.mod_lowerer.stubs.is_empty()
            || !call.keywords.is_empty()
            || call.args.iter().any(|a| matches!(a, Expr::Starred(_)))
        {
            return None;
        }
        let is_global = |this: &Self, id: SymbolId| {
            matches!(
                this.mod_lowerer.sema.classify(this.scope_id, id),
                VarClassification::GlobalImplicit | VarClassification::GlobalExplicit
            )
        };
        let is_local = |this: &Self, id: SymbolId| {
            matches!(
                this.mod_lowerer.sema.classify(this.scope_id, id),
                VarClassification::Local
            )
        };

        // 1. Native C++ class method stub (`obj.method(a, b)` -> `__pyc_native__(..., obj._ptr, a, b)`).
        if let Expr::Attribute(attr) = &*call.func
            && let Expr::Name(obj) = &*attr.value
        {
            let mname = self.mod_lowerer.interner.resolve(attr.attr);
            let cls_and_cache = if is_local(self, obj.id) {
                self.stub_local_instances
                    .get(&obj.id)
                    .cloned()
                    .map(|cls| (cls, self.stub_local_ptr_cache.get(&obj.id).copied()))
            } else if is_global(self, obj.id) {
                self.mod_lowerer
                    .stub_global_instances
                    .get(&obj.id)
                    .cloned()
                    .map(|cls| (cls, None))
            } else {
                None
            };
            if let Some(((module, cls), cached_ptr_loc)) = cls_and_cache
                && let Some(stub) = self
                    .mod_lowerer
                    .stubs
                    .get_method(&module, &cls, mname)
                    .cloned()
                && stub.params.len() == call.args.len() + 1
                && stub.params.first() == Some(&NativeTy::Ptr)
            {
                let self_ptr = if let Some(ptr_loc) = cached_ptr_loc {
                    self.emit(IrType::Int64, IrOp::LoadLocal(ptr_loc))
                } else {
                    let obj_val = self.lower_expr(&attr.value);
                    let ptr_box = self.emit(IrType::Dyn, IrOp::GetAttr(obj_val, "_ptr".to_owned()));
                    self.check_exc();
                    ptr_box
                };
                let mut arg_vals = Vec::with_capacity(call.args.len() + 1);
                arg_vals.push(self_ptr);
                for a in &call.args {
                    arg_vals.push(self.lower_expr(a));
                }
                return Some(self.emit_native_call(
                    stub.lib,
                    stub.sym,
                    stub.params,
                    stub.ret,
                    arg_vals,
                ));
            }
        }

        // 2. Top-level module function stub (`mathlib.add_mul(x, y)` or `from mathlib import add_mul`).
        let stub = match &*call.func {
            Expr::Attribute(attr) => {
                let Expr::Name(m) = &*attr.value else {
                    return None;
                };
                if !is_global(self, m.id) {
                    return None;
                }
                let module = self.mod_lowerer.stub_module_aliases.get(&m.id)?;
                let func = self.mod_lowerer.interner.resolve(attr.attr);
                self.mod_lowerer.stubs.get(module, func)?.clone()
            }
            Expr::Name(n) => {
                if !is_global(self, n.id) {
                    return None;
                }
                let (module, func) = self.mod_lowerer.stub_from_imports.get(&n.id)?;
                self.mod_lowerer.stubs.get(module, func)?.clone()
            }
            _ => return None,
        };
        if stub.py_arity != call.args.len() {
            return None;
        }
        let mut py_vals = Vec::with_capacity(call.args.len());
        for a in &call.args {
            py_vals.push(self.lower_expr(a));
        }
        let mut arg_vals = Vec::with_capacity(stub.arg_map.len());
        for &m in &stub.arg_map {
            match m {
                crate::native_stub::StubArgMap::Param(idx) => {
                    arg_vals.push(*py_vals.get(idx)?);
                }
                crate::native_stub::StubArgMap::LenOf(idx) => {
                    let target = *py_vals.get(idx)?;
                    arg_vals.push(self.emit(IrType::Int64, IrOp::SeqLen(target)));
                }
            }
        }
        Some(self.emit_native_call(stub.lib, stub.sym, stub.params, stub.ret, arg_vals))
    }

    pub(super) fn lower_call(&mut self, call: &'a pyc_ast::ExprCall) -> ValueId {
        if let Some(native) = self.try_lower_native_call(call) {
            return native;
        }
        if let Some(native) = self.try_lower_native_stub_call(call) {
            return native;
        }
        if let Some(fast_sum) = self.try_lower_sum_range_genexpr(call) {
            return fast_sum;
        }

        let has_star_arg = call.args.iter().any(|a| matches!(a, Expr::Starred(_)));
        let has_star_kw = call.keywords.iter().any(|k| k.arg.is_none());

        // Check if this is a direct static call to a known top-level function!
        if !has_star_arg
            && !has_star_kw
            && call.keywords.is_empty()
            && let Expr::Name(callee) = &*call.func
            && matches!(
                self.mod_lowerer.sema.classify(self.scope_id, callee.id),
                VarClassification::GlobalImplicit | VarClassification::GlobalExplicit
            )
            && let Some(known) = self.mod_lowerer.known_fns.get(&callee.id).copied()
            && call.args.len() == known.arity
        {
            let mut arg_vals = Vec::with_capacity(call.args.len());
            for a in &call.args {
                arg_vals.push(self.lower_expr(a));
            }
            let res = self.emit(
                IrType::Dyn,
                IrOp::CallDirect {
                    func: known.id,
                    args: arg_vals,
                },
            );
            self.check_exc();
            return res;
        }

        let callee = self.lower_expr(&call.func);

        if has_star_arg || has_star_kw {
            let args_list = self.emit(IrType::Dyn, IrOp::MakeList(Vec::new()));
            for a in &call.args {
                if let Expr::Starred(st) = a {
                    let v = self.lower_expr(&st.value);
                    self.emit(IrType::Dyn, IrOp::ListExtend(args_list, v));
                    self.check_exc();
                } else {
                    let v = self.lower_expr(a);
                    self.emit(IrType::Dyn, IrOp::ListAppend(args_list, v));
                }
            }
            let kwargs_dict = self.emit(IrType::Dyn, IrOp::MakeDict(Vec::new()));
            for kw in &call.keywords {
                if let Some(arg_sym) = kw.arg {
                    let k = self.emit(
                        IrType::Dyn,
                        IrOp::ConstStr(self.mod_lowerer.interner.resolve(arg_sym).to_owned()),
                    );
                    let v = self.lower_expr(&kw.value);
                    self.emit(IrType::Dyn, IrOp::DictSet(kwargs_dict, k, v));
                } else {
                    let v = self.lower_expr(&kw.value);
                    self.emit(IrType::Dyn, IrOp::DictUpdate(kwargs_dict, v));
                    self.check_exc();
                }
            }
            let res = self.emit(
                IrType::Dyn,
                IrOp::CallDynEx {
                    callee,
                    args_list,
                    kwargs_dict,
                },
            );
            self.check_exc();
            return res;
        }

        let mut arg_vals = Vec::with_capacity(call.args.len());
        for a in &call.args {
            arg_vals.push(self.lower_expr(a));
        }
        let mut kw_names = Vec::with_capacity(call.keywords.len());
        let mut kw_vals = Vec::with_capacity(call.keywords.len());
        for kw in &call.keywords {
            if let Some(arg_sym) = kw.arg {
                kw_names.push(self.mod_lowerer.interner.resolve(arg_sym).to_owned());
                kw_vals.push(self.lower_expr(&kw.value));
            }
        }
        let res = self.emit(
            IrType::Dyn,
            IrOp::CallDyn {
                callee,
                args: arg_vals,
                kw_names,
                kw_vals,
            },
        );
        self.check_exc();
        res
    }
}
