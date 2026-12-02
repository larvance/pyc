//! Statement lowering, `finally` unwinding, function definitions, and class definitions.

use pyc_ast::{Expr, HasRange, Stmt, StmtClassDef, StmtFunctionDef};

use crate::ir::{IrFunction, IrOp, IrType, Terminator, ValueId};

use super::LoopTarget;
use super::builder::FnBuilder;
use super::prescan::{
    extract_docstring, parse_type_hint, scan_stmts_introspection, stmt_slice_contains_yield,
};

impl<'m, 'a> FnBuilder<'m, 'a> {
    pub(super) fn lower_stmts(&mut self, stmts: &'a [Stmt]) {
        for stmt in stmts {
            if self.is_terminated() {
                break;
            }
            self.lower_stmt(stmt);
        }
    }

    pub(super) fn lower_stmt(&mut self, stmt: &'a Stmt) {
        let line = self.mod_lowerer.line_of(stmt.range());
        if line > 0 && line != self.last_line {
            self.last_line = line;
            self.emit(IrType::Dyn, IrOp::SetLine(line));
        }
        match stmt {
            Stmt::FunctionDef(f) => self.lower_function_def(f),
            Stmt::ClassDef(c) => self.lower_class_def(c),
            Stmt::Return(r) => {
                let val = match &r.value {
                    Some(e) => self.lower_expr(e),
                    None => self.emit_none(),
                };
                if !self.finally_stack.is_empty() {
                    let ret_loc = self.new_temp_local("ret");
                    self.emit(IrType::Dyn, IrOp::StoreLocal(ret_loc, val));
                    self.run_finally_blocks(0);
                    if !self.is_terminated() {
                        for _ in 0..self.handled_exc_depth {
                            self.emit(IrType::Dyn, IrOp::PopHandledExc);
                        }
                        let final_val = self.emit(IrType::Dyn, IrOp::LoadLocal(ret_loc));
                        self.terminate(Terminator::Return(final_val));
                    }
                } else if !self.is_terminated() {
                    for _ in 0..self.handled_exc_depth {
                        self.emit(IrType::Dyn, IrOp::PopHandledExc);
                    }
                    self.terminate(Terminator::Return(val));
                }
            }
            Stmt::Assign(a) => {
                fn plain_seq(e: &Expr) -> Option<&[Expr]> {
                    let elts = match e {
                        Expr::Tuple(t) => t.elts.as_slice(),
                        Expr::List(l) => l.elts.as_slice(),
                        _ => return None,
                    };
                    if elts.iter().any(|x| matches!(x, Expr::Starred(_))) {
                        None
                    } else {
                        Some(elts)
                    }
                }
                if a.targets.len() == 1
                    && let (Some(lhs_elts), Some(rhs_elts)) =
                        (plain_seq(&a.targets[0]), plain_seq(&a.value))
                    && lhs_elts.len() == rhs_elts.len()
                {
                    let vals: Vec<ValueId> = rhs_elts.iter().map(|e| self.lower_expr(e)).collect();
                    for (target, val) in lhs_elts.iter().zip(vals) {
                        self.lower_assign_target(target, val);
                    }
                } else {
                    let val = self.lower_expr(&a.value);
                    for target in &a.targets {
                        self.lower_assign_target(target, val);
                    }
                    if a.targets.len() == 1 {
                        self.record_native_local_ctor(&a.targets[0], &a.value, val);
                    }
                }
            }
            Stmt::AnnAssign(a) => {
                // Record PEP 484 type annotation hint on simple local assignments (`x: int = 0`).
                if a.simple
                    && let Expr::Name(n) = &*a.target
                    && let Some(hint) = parse_type_hint(&a.annotation, self.mod_lowerer.interner)
                    && let Some(&(loc, false)) = self.sym_locals.get(&n.id)
                    && let Some(decl) = self.func.locals.get_mut(loc.index())
                {
                    decl.annotated_ty = Some(hint);
                }
                if let Some(val_expr) = &a.value {
                    let val = self.lower_expr(val_expr);
                    self.lower_assign_target(&a.target, val);
                    if a.simple {
                        self.record_native_local_ctor(&a.target, val_expr, val);
                    }
                }
                if a.simple
                    && let Some(dict_loc) = self.class_dict
                    && let Expr::Name(n) = &*a.target
                {
                    let field_name = self.mod_lowerer.interner.resolve(n.id).to_owned();
                    let ann_val = self.lower_expr(&a.annotation);
                    let cls_dict = self.emit(IrType::Dyn, IrOp::LoadLocal(dict_loc));
                    let k_ann =
                        self.emit(IrType::Dyn, IrOp::ConstStr("__annotations__".to_owned()));
                    let ann_dict = self.emit(IrType::Dyn, IrOp::GetItem(cls_dict, k_ann));
                    self.check_exc();
                    let k_field = self.emit(IrType::Dyn, IrOp::ConstStr(field_name));
                    self.emit(IrType::Dyn, IrOp::SetItem(ann_dict, k_field, ann_val));
                    self.check_exc();
                }
            }
            Stmt::AugAssign(a) => self.lower_aug_assign(&a.target, a.op, &a.value),
            Stmt::Delete(d) => {
                for target in &d.targets {
                    self.lower_delete_target(target);
                }
            }
            Stmt::If(i) => {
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
                self.last_line = 0;
                self.lower_stmts(&i.body);
                if !self.is_terminated() {
                    self.terminate(Terminator::jump(merge_bb));
                }

                self.cur_bb = else_bb;
                self.last_line = 0;
                self.lower_stmts(&i.orelse);
                if !self.is_terminated() {
                    self.terminate(Terminator::jump(merge_bb));
                }

                self.cur_bb = merge_bb;
                self.last_line = 0;
            }
            Stmt::While(w) => {
                let while_line = self.mod_lowerer.line_of(w.range);
                let head_bb = self.new_block();
                let body_bb = self.new_block();
                let else_bb = self.new_block();
                let exit_bb = self.new_block();

                self.terminate(Terminator::jump(head_bb));

                self.cur_bb = head_bb;
                if self.mod_lowerer.uses_tracing && while_line > 0 {
                    self.emit(IrType::Dyn, IrOp::SetLine(while_line));
                    self.last_line = while_line;
                }
                let test_v = self.lower_expr(&w.test);
                let cond = self.emit(IrType::Bool, IrOp::DynTruthy(test_v));
                self.terminate(Terminator::Branch {
                    cond,
                    then_bb: body_bb,
                    else_bb,
                    then_args: Vec::new(),
                    else_args: Vec::new(),
                });

                self.loop_stack.push(LoopTarget {
                    break_bb: exit_bb,
                    continue_bb: head_bb,
                    finally_depth: self.finally_stack.len(),
                    handled_exc_depth: self.handled_exc_depth,
                });
                self.cur_bb = body_bb;
                self.lower_stmts(&w.body);
                if !self.is_terminated() {
                    self.terminate(Terminator::jump(head_bb));
                }
                self.loop_stack.pop();

                self.cur_bb = else_bb;
                self.last_line = 0;
                self.lower_stmts(&w.orelse);
                if !self.is_terminated() {
                    self.terminate(Terminator::jump(exit_bb));
                }

                self.cur_bb = exit_bb;
                self.last_line = 0;
            }
            Stmt::For(f) => self.lower_for(f),
            Stmt::Break(_) => {
                if let Some(target) = self.loop_stack.last().copied() {
                    self.run_finally_blocks(target.finally_depth);
                    if !self.is_terminated() {
                        for _ in target.handled_exc_depth..self.handled_exc_depth {
                            self.emit(IrType::Dyn, IrOp::PopHandledExc);
                        }
                        self.terminate(Terminator::jump(target.break_bb));
                    }
                }
            }
            Stmt::Continue(_) => {
                if let Some(target) = self.loop_stack.last().copied() {
                    self.run_finally_blocks(target.finally_depth);
                    if !self.is_terminated() {
                        for _ in target.handled_exc_depth..self.handled_exc_depth {
                            self.emit(IrType::Dyn, IrOp::PopHandledExc);
                        }
                        self.terminate(Terminator::jump(target.continue_bb));
                    }
                }
            }
            Stmt::Try(t) => self.lower_try(t),
            Stmt::With(w) => self.lower_with(w),
            Stmt::Match(m) => self.lower_match(m),
            Stmt::Raise(r) => {
                let exc_val = r.exc.as_deref().map(|e| self.lower_expr(e));
                if let Some(cause_expr) = &r.cause {
                    let cause_val = self.lower_expr(cause_expr);
                    let ev = exc_val.unwrap_or_else(|| self.emit_none());
                    self.emit(IrType::Dyn, IrOp::RaiseFrom(ev, cause_val));
                } else {
                    self.emit(IrType::Dyn, IrOp::Raise(exc_val));
                }
                let target = self.active_exc_target();
                if !self.is_terminated() {
                    self.terminate(Terminator::jump(target));
                }
            }
            Stmt::Assert(a) => {
                if self.mod_lowerer.optimize_level >= 1 {
                    return;
                }
                let test_v = self.lower_expr(&a.test);
                let ok = self.emit(IrType::Bool, IrOp::DynTruthy(test_v));
                let ok_bb = self.new_block();
                let fail_bb = self.new_block();
                self.terminate(Terminator::branch(ok, ok_bb, fail_bb));

                self.cur_bb = fail_bb;
                let msg_v = a.msg.as_deref().map(|m| self.lower_expr(m));
                self.emit(IrType::Dyn, IrOp::AssertFail(msg_v));
                let target = self.active_exc_target();
                if !self.is_terminated() {
                    self.terminate(Terminator::jump(target));
                }

                self.cur_bb = ok_bb;
            }
            Stmt::Import(imp) => {
                for alias in &imp.names {
                    let mod_name = self.mod_lowerer.interner.resolve(alias.name).to_owned();
                    let mod_val = self.emit(IrType::Dyn, IrOp::ImportModule(mod_name.clone()));
                    self.check_exc();
                    if let Some(asname) = alias.asname {
                        self.store_symbol(asname, mod_val);
                    } else if let Some((top, _)) = mod_name.split_once('.') {
                        // In Python, `import pkg.sub` binds the top-level package `pkg`!
                        let top_val = self.emit(IrType::Dyn, IrOp::ImportModule(top.to_owned()));
                        self.check_exc();
                        if let Some(top_sym) = self.mod_lowerer.interner.get(top) {
                            self.store_symbol(top_sym, top_val);
                        } else {
                            self.emit(IrType::Dyn, IrOp::StoreGlobal(top.to_owned(), top_val));
                        }
                    } else {
                        self.store_symbol(alias.name, mod_val);
                    }
                }
            }
            Stmt::ImportFrom(imp) => {
                let raw_mod = imp
                    .module
                    .map(|s| self.mod_lowerer.interner.resolve(s).to_owned())
                    .unwrap_or_default();
                if imp.level == 0 && raw_mod == "__future__" {
                    return;
                }
                let spec = if imp.level > 0 {
                    format!("{}{}", ".".repeat(imp.level as usize), raw_mod)
                } else {
                    raw_mod
                };
                let mod_val = self.emit(IrType::Dyn, IrOp::ImportModule(spec));
                self.check_exc();
                for alias in &imp.names {
                    let attr = self.mod_lowerer.interner.resolve(alias.name).to_owned();
                    if attr == "*" {
                        self.emit(IrType::Dyn, IrOp::ImportStar(mod_val));
                        self.check_exc();
                        continue;
                    }
                    let val = self.emit(IrType::Dyn, IrOp::ImportFromAttr(mod_val, attr));
                    self.check_exc();
                    let bind = alias.asname.unwrap_or(alias.name);
                    self.store_symbol(bind, val);
                }
            }
            Stmt::TypeAlias(ta) => {
                // PEP 695 `type Alias = T`: bind alias name to None/placeholder or value.
                let val = self.emit_none();
                self.lower_assign_target(&ta.name, val);
            }
            Stmt::Expr(e) => {
                let _ = self.lower_expr(&e.value);
            }
            Stmt::Global(_) | Stmt::Nonlocal(_) | Stmt::Pass(_) | Stmt::Error(_) => {}
        }
    }

    pub(super) fn run_finally_blocks(&mut self, down_to: usize) {
        if down_to >= self.finally_stack.len() {
            return;
        }
        let saved: Vec<&'a [Stmt]> = self.finally_stack.split_off(down_to);
        for (rev_idx, fb) in saved.iter().rev().enumerate() {
            if self.is_terminated() {
                break;
            }
            // While emitting an inner `finally`, outer `finally` blocks remain active.
            let remaining_outer = saved.len() - 1 - rev_idx;
            self.finally_stack
                .extend_from_slice(&saved[..remaining_outer]);
            self.lower_stmts(fb);
            self.finally_stack.truncate(down_to);
        }
        self.finally_stack.extend(saved);
    }

    pub(super) fn lower_function_def(&mut self, f: &'a StmtFunctionDef) {
        // 1. Evaluate decorators in enclosing scope (top-to-bottom).
        let mut decorators = Vec::with_capacity(f.decorator_list.len());
        for dec in &f.decorator_list {
            decorators.push(self.lower_expr(dec));
        }

        // 2. Evaluate default arguments in enclosing scope.
        let mut defaults = Vec::with_capacity(f.args.defaults.len());
        for d in &f.args.defaults {
            defaults.push(self.lower_expr(d));
        }
        let mut kw_defaults = Vec::new();
        for (kw_arg, kw_def) in f.args.kwonlyargs.iter().zip(f.args.kw_defaults.iter()) {
            if let Some(expr) = kw_def {
                let v = self.lower_expr(expr);
                let name = self.mod_lowerer.interner.resolve(kw_arg.arg).to_owned();
                kw_defaults.push((name, v));
            }
        }

        // 3. Collect closure captures from enclosing scope.
        let fn_scope_id = self
            .mod_lowerer
            .sema
            .node_scopes
            .get(&f.range)
            .copied()
            .unwrap_or(self.scope_id);
        let captures = self.collect_captures(fn_scope_id);

        // 4. Lower function body into its own `IrFunction`.
        let fn_name = self.mod_lowerer.interner.resolve(f.name).to_owned();
        let fn_id = self
            .mod_lowerer
            .preallocated_defs
            .get(&f.range)
            .copied()
            .unwrap_or_else(|| self.mod_lowerer.alloc_func_slot(fn_name.clone()));

        let ret_hint = f
            .returns
            .as_deref()
            .and_then(|e| parse_type_hint(e, self.mod_lowerer.interner));

        let qualname = if self.qualname_prefix.is_empty() {
            fn_name.clone()
        } else {
            format!("{}.{fn_name}", self.qualname_prefix)
        };
        let fn_doc = if self.mod_lowerer.optimize_level >= 2 {
            None
        } else {
            extract_docstring(&f.body)
        };
        let child_prefix = format!("{qualname}.<locals>");

        let fn_flags = scan_stmts_introspection(&f.body, self.mod_lowerer.interner);
        let fn_needs_locals = fn_flags.needs_frame_locals
            || self.mod_lowerer.uses_tracing
            || self.mod_lowerer.uses_frame_introspection
            || self.mod_lowerer.trace_enabled;
        let fn_no_inline = fn_needs_locals;

        let has_yield = stmt_slice_contains_yield(&f.body);
        let is_coro_or_gen = has_yield || f.is_async;

        let (param_names, kwonly_count, has_vararg, has_kwarg) = if is_coro_or_gen {
            let gen_kind: u8 = match (f.is_async, has_yield) {
                (false, true) => 0,
                (true, false) => 1,
                (true, true) => 2,
                (false, false) => 0,
            };
            let resume_fn_id = self
                .mod_lowerer
                .alloc_func_slot(format!("{fn_name}$resume"));
            let (body_fn, orig_unwind_bb) = {
                let mut sub =
                    FnBuilder::new(self.mod_lowerer, resume_fn_id, fn_name.clone(), fn_scope_id);
                sub.qualname_prefix = child_prefix;
                sub.in_coro = true;
                sub.track_frame_locals = fn_needs_locals;
                sub.func.annotated_return = ret_hint;
                sub.func.no_inline = fn_no_inline;
                sub.init_scope_locals(Some(&f.args));
                sub.lower_stmts(&f.body);
                let ubb = sub.unwind_bb;
                (sub.finish(), ubb)
            };
            let param_types = body_fn.param_types.clone();
            let param_names = body_fn.param_names.clone();
            let free_var_count = body_fn.free_var_count;
            let kwonly_count = body_fn.kwonly_count;
            let has_vararg = body_fn.has_vararg;
            let has_kwarg = body_fn.has_kwarg;

            let split = crate::coro_split::split_coroutine(body_fn, resume_fn_id, orig_unwind_bb);
            self.mod_lowerer.functions[resume_fn_id.index()] = split.resume_fn;

            // Build thin wrapper function at `fn_id` that allocates the resumable generator/coroutine.
            let def_line = self.mod_lowerer.line_of(f.range);
            let mut wrapper = IrFunction {
                id: fn_id,
                name: fn_name.clone(),
                param_types: param_types.clone(),
                param_names: param_names.clone(),
                annotated_return: ret_hint,
                builtin_coercions: self.mod_lowerer.builtin_coercions,
                return_type: IrType::Dyn,
                free_var_count,
                kwonly_count,
                has_vararg,
                has_kwarg,
                is_specialized: false,
                deopt_fallback: None,
                global_name: None,
                is_pure: false,
                source_line: def_line,
                frame_layout: None,
                no_inline: fn_no_inline,
                branch_weights: Vec::new(),
                locals: Vec::new(),
                blocks: Vec::new(),
                next_value: 0,
            };
            let entry_bb = wrapper.new_block();
            let mut init_args = Vec::with_capacity(param_types.len() + free_var_count as usize);
            for idx in 0..param_types.len() {
                let p = wrapper.emit(
                    entry_bb,
                    IrType::Dyn,
                    IrOp::Param(u32::try_from(idx).unwrap_or(u32::MAX)),
                );
                init_args.push(p);
            }
            for idx in 0..free_var_count {
                let c = wrapper.emit(entry_bb, IrType::Dyn, IrOp::LoadClosureEnv(idx));
                init_args.push(c);
            }
            let gen_obj = wrapper.emit(
                entry_bb,
                IrType::Dyn,
                IrOp::MakeGenerator {
                    resume_func: resume_fn_id,
                    kind: gen_kind,
                    name: fn_name.clone(),
                    num_slots: split.num_slots,
                    init_args,
                },
            );
            wrapper.terminate(entry_bb, Terminator::Return(gen_obj));
            self.mod_lowerer.functions[fn_id.index()] = wrapper;

            (param_names, kwonly_count, has_vararg, has_kwarg)
        } else {
            let def_line = self.mod_lowerer.line_of(f.range);
            let is_top_direct = self.mod_lowerer.preallocated_defs.contains_key(&f.range);
            let compiled_fn = {
                let mut sub = FnBuilder::new(self.mod_lowerer, fn_id, fn_name.clone(), fn_scope_id);
                sub.qualname_prefix = child_prefix;
                sub.track_frame_locals = fn_needs_locals;
                sub.func.annotated_return = ret_hint;
                sub.func.source_line = def_line;
                sub.func.no_inline = fn_no_inline;
                if is_top_direct {
                    sub.func.global_name = Some(fn_name.clone());
                }
                sub.init_scope_locals(Some(&f.args));
                sub.prescan_native_locals(Some(&f.args), &f.body);
                sub.lower_stmts(&f.body);
                sub.finish()
            };
            let param_names = compiled_fn.param_names.clone();
            let kwonly_count = compiled_fn.kwonly_count;
            let has_vararg = compiled_fn.has_vararg;
            let has_kwarg = compiled_fn.has_kwarg;
            self.mod_lowerer.functions[fn_id.index()] = compiled_fn;
            (param_names, kwonly_count, has_vararg, has_kwarg)
        };

        // 5. Construct closure object, attach metadata (`__qualname__`, `__doc__`), apply decorators, and bind name.
        let mut fn_val = self.emit(
            IrType::Dyn,
            IrOp::MakeFunc {
                func: fn_id,
                name: fn_name.clone(),
                captures,
                defaults,
                kw_defaults,
                param_names,
                kwonly_count,
                has_vararg,
                has_kwarg,
            },
        );
        if qualname != fn_name {
            let qv = self.emit(IrType::Dyn, IrOp::ConstStr(qualname));
            self.emit(
                IrType::Dyn,
                IrOp::SetAttr(fn_val, "__qualname__".to_owned(), qv),
            );
            self.check_exc();
        }
        if let Some(doc) = fn_doc {
            let dv = self.emit(IrType::Dyn, IrOp::ConstStr(doc));
            self.emit(IrType::Dyn, IrOp::SetAttr(fn_val, "__doc__".to_owned(), dv));
            self.check_exc();
        }

        for dec in decorators.into_iter().rev() {
            fn_val = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: dec,
                    args: vec![fn_val],
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            self.check_exc();
        }

        self.store_symbol(f.name, fn_val);
    }

    pub(super) fn lower_class_def(&mut self, c: &'a StmtClassDef) {
        let mut decorators = Vec::with_capacity(c.decorator_list.len());
        for dec in &c.decorator_list {
            decorators.push(self.lower_expr(dec));
        }

        let mut bases = Vec::with_capacity(c.bases.len());
        for base in &c.bases {
            bases.push(self.lower_expr(base));
        }

        let mut keywords: Vec<(String, ValueId)> = Vec::with_capacity(c.keywords.len());
        for kw in &c.keywords {
            if let Some(arg) = kw.arg {
                let kname = self.mod_lowerer.interner.resolve(arg).to_owned();
                let kval = self.lower_expr(&kw.value);
                keywords.push((kname, kval));
            }
        }

        let cls_scope_id = self
            .mod_lowerer
            .sema
            .node_scopes
            .get(&c.range)
            .copied()
            .unwrap_or(self.scope_id);
        let captures = self.collect_captures(cls_scope_id);

        let cls_name = self.mod_lowerer.interner.resolve(c.name).to_owned();
        let qualname = if self.qualname_prefix.is_empty() {
            cls_name.clone()
        } else {
            format!("{}.{cls_name}", self.qualname_prefix)
        };
        let cls_doc = if self.mod_lowerer.optimize_level >= 2 {
            None
        } else {
            extract_docstring(&c.body)
        };
        let body_fn_name = self
            .mod_lowerer
            .next_anon_name(&format!("class_{cls_name}"));
        let body_fn_id = self.mod_lowerer.alloc_func_slot(body_fn_name.clone());

        let compiled_body = {
            let mut sub = FnBuilder::new(
                self.mod_lowerer,
                body_fn_id,
                body_fn_name.clone(),
                cls_scope_id,
            );
            sub.qualname_prefix = qualname.clone();
            // Parameter 0 is the class namespace dict.
            sub.func.param_types.push(IrType::Dyn);
            sub.func.param_names.push("__class_dict__".to_owned());
            let dict_loc = sub
                .func
                .new_local("__class_dict__", IrType::Dyn, None, true, false);
            let p0 = sub.emit(IrType::Dyn, IrOp::Param(0));
            sub.emit(IrType::Dyn, IrOp::StoreLocal(dict_loc, p0));
            sub.class_dict = Some(dict_loc);
            // Populate standard Python class metadata (`__qualname__`, `__doc__`) into namespace.
            let k_qn = sub.emit(IrType::Dyn, IrOp::ConstStr("__qualname__".to_owned()));
            let v_qn = sub.emit(IrType::Dyn, IrOp::ConstStr(qualname));
            sub.emit(IrType::Dyn, IrOp::SetItem(p0, k_qn, v_qn));
            sub.check_exc();
            if let Some(doc) = cls_doc {
                let k_doc = sub.emit(IrType::Dyn, IrOp::ConstStr("__doc__".to_owned()));
                let v_doc = sub.emit(IrType::Dyn, IrOp::ConstStr(doc));
                sub.emit(IrType::Dyn, IrOp::SetItem(p0, k_doc, v_doc));
                sub.check_exc();
            }
            if c.body.iter().any(|s| matches!(s, Stmt::AnnAssign(_))) {
                let k_ann = sub.emit(IrType::Dyn, IrOp::ConstStr("__annotations__".to_owned()));
                let v_ann = sub.emit(IrType::Dyn, IrOp::MakeDict(Vec::new()));
                sub.emit(IrType::Dyn, IrOp::SetItem(p0, k_ann, v_ann));
                sub.check_exc();
            }
            sub.init_scope_locals(None);
            sub.lower_stmts(&c.body);
            sub.finish()
        };
        let has_captures = !captures.is_empty();
        self.mod_lowerer.functions[body_fn_id.index()] = compiled_body;

        let dict = if bases.is_empty() && keywords.is_empty() {
            self.emit(IrType::Dyn, IrOp::MakeDict(Vec::new()))
        } else {
            let d = self.emit(
                IrType::Dyn,
                IrOp::PrepareClass {
                    name: cls_name.clone(),
                    bases: bases.clone(),
                    keywords: keywords.clone(),
                },
            );
            self.check_exc();
            d
        };
        if has_captures {
            let cls_fn = self.emit(
                IrType::Dyn,
                IrOp::MakeFunc {
                    func: body_fn_id,
                    name: body_fn_name,
                    captures,
                    defaults: Vec::new(),
                    kw_defaults: Vec::new(),
                    param_names: vec!["__class_dict__".to_owned()],
                    kwonly_count: 0,
                    has_vararg: false,
                    has_kwarg: false,
                },
            );
            let _ = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: cls_fn,
                    args: vec![dict],
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
        } else {
            let _ = self.emit(
                IrType::Dyn,
                IrOp::CallDirect {
                    func: body_fn_id,
                    args: vec![dict],
                },
            );
        }
        self.check_exc();

        let mut cls_val = self.emit(
            IrType::Dyn,
            IrOp::MakeClass {
                name: cls_name,
                bases,
                dict,
                keywords,
            },
        );
        self.check_exc();

        for dec in decorators.into_iter().rev() {
            cls_val = self.emit(
                IrType::Dyn,
                IrOp::CallDyn {
                    callee: dec,
                    args: vec![cls_val],
                    kw_names: Vec::new(),
                    kw_vals: Vec::new(),
                },
            );
            self.check_exc();
        }

        self.store_symbol(c.name, cls_val);
    }
}
