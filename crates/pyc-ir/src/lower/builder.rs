//! Per-function CFG/SSA builder core state, symbol/cell binding, and native local caching.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ast::{Arguments, Expr, Stmt};
use pyc_sema::{ScopeId, ScopeKind, VarClassification};
use pyc_source::SymbolId;

use crate::ir::{
    BlockId, FrameLayout, FrameLocalDesc, FuncId, IrFunction, IrOp, IrType, LocalId, Terminator,
    ValueId,
};

use super::prescan::{collect_stmt_top_assigns, parse_type_hint, scan_stmt_ptr_mutations};
use super::{LoopTarget, ModuleLowerer};

// =========================================================================
// Per-Function CFG + SSA Builder
// =========================================================================

pub(super) struct FnBuilder<'m, 'a> {
    pub(super) mod_lowerer: &'m mut ModuleLowerer<'a>,
    pub(super) func: IrFunction,
    pub(super) cur_bb: BlockId,
    pub(super) unwind_bb: BlockId,
    pub(super) scope_id: ScopeId,
    /// Maps lexical symbol -> `(LocalId, is_cell_wrapper)`.
    pub(super) sym_locals: FxHashMap<SymbolId, (LocalId, bool)>,
    /// When lowering a `class` body, holds the class namespace dict local slot.
    pub(super) class_dict: Option<LocalId>,
    /// Tracks class attributes assigned so far inside a class body.
    pub(super) class_assigned: FxHashSet<SymbolId>,
    /// Qualified name prefix for nested classes/functions (`__qualname__`).
    pub(super) qualname_prefix: String,
    /// True when lowering a generator, lazy genexpr, or `async def` coroutine body.
    pub(super) in_coro: bool,
    pub(super) loop_stack: Vec<LoopTarget>,
    pub(super) exc_stack: Vec<BlockId>,
    pub(super) finally_stack: Vec<&'a [Stmt]>,
    pub(super) handled_exc_depth: usize,
    pub(super) track_frame_locals: bool,
    pub(super) temp_counter: u32,
    pub(super) last_line: u32,
    pub(super) inline_loop_vars: FxHashMap<SymbolId, LocalId>,
    /// Local symbols assigned at most once in this function body (eligible for native class tracking).
    pub(super) single_assign_locals: FxHashSet<SymbolId>,
    /// Local symbols whose `._ptr` may be mutated (via `.close()`, `._ptr = ...`, `del`, or escaping call arg).
    pub(super) ptr_mutated_locals: FxHashSet<SymbolId>,
    /// Known native C++ class instances held in single-assigned locals (`sym -> (module, class)`).
    pub(super) stub_local_instances: FxHashMap<SymbolId, (String, String)>,
    /// Unboxed `i64` `_ptr` register caches for non-mutated local native instances.
    pub(super) stub_local_ptr_cache: FxHashMap<SymbolId, LocalId>,
}

impl<'m, 'a> FnBuilder<'m, 'a> {
    pub(super) fn new(
        mod_lowerer: &'m mut ModuleLowerer<'a>,
        id: FuncId,
        name: String,
        scope_id: ScopeId,
    ) -> Self {
        let mut func = IrFunction {
            id,
            name,
            param_types: Vec::new(),
            param_names: Vec::new(),
            annotated_return: None,
            builtin_coercions: mod_lowerer.builtin_coercions,
            return_type: IrType::Dyn,
            free_var_count: 0,
            kwonly_count: 0,
            has_vararg: false,
            has_kwarg: false,
            is_specialized: false,
            deopt_fallback: None,
            global_name: None,
            is_pure: false,
            source_line: 1,
            frame_layout: None,
            no_inline: false,
            branch_weights: Vec::new(),
            locals: Vec::new(),
            blocks: Vec::new(),
            next_value: 0,
        };
        let entry_bb = func.new_block();
        let unwind_bb = func.new_block();
        let dummy = func.emit(unwind_bb, IrType::Dyn, IrOp::ConstNone);
        func.terminate(unwind_bb, Terminator::Return(dummy));

        Self {
            mod_lowerer,
            func,
            cur_bb: entry_bb,
            unwind_bb,
            scope_id,
            sym_locals: FxHashMap::default(),
            class_dict: None,
            class_assigned: FxHashSet::default(),
            qualname_prefix: String::new(),
            in_coro: false,
            loop_stack: Vec::new(),
            exc_stack: Vec::new(),
            finally_stack: Vec::new(),
            handled_exc_depth: 0,
            track_frame_locals: false,
            temp_counter: 0,
            last_line: 0,
            inline_loop_vars: FxHashMap::default(),
            single_assign_locals: FxHashSet::default(),
            ptr_mutated_locals: FxHashSet::default(),
            stub_local_instances: FxHashMap::default(),
            stub_local_ptr_cache: FxHashMap::default(),
        }
    }

    /// Prescans a function's parameters and body to identify single-assigned native C++ class
    /// locals and conservatively determine which locals never mutate `._ptr` or escape.
    pub(super) fn prescan_native_locals(
        &mut self,
        args: Option<&'a pyc_ast::Arguments>,
        body: &'a [Stmt],
    ) {
        if self.mod_lowerer.stubs.is_empty() {
            return;
        }
        let mut counts: FxHashMap<SymbolId, u32> = FxHashMap::default();
        if let Some(a) = args {
            for p in a
                .posonlyargs
                .iter()
                .chain(a.args.iter())
                .chain(a.kwonlyargs.iter())
            {
                *counts.entry(p.arg).or_insert(0) += 1;
            }
        }
        for stmt in body {
            collect_stmt_top_assigns(stmt, &mut counts);
        }
        for (sym, cnt) in counts {
            if cnt == 1 {
                self.single_assign_locals.insert(sym);
            }
        }
        // Conservatively mark any local that has `.close()`, `._ptr = ...`, `del x`, or is
        // passed as an argument (potential alias/escape) as `ptr_mutated_locals`.
        let mut mutated = FxHashSet::default();
        for stmt in body {
            scan_stmt_ptr_mutations(stmt, self.mod_lowerer.interner, &mut mutated);
        }
        self.ptr_mutated_locals = mutated;

        // Also seed annotated parameters (`def run(b: g.Box)`).
        if let Some(a) = args {
            for p in a
                .posonlyargs
                .iter()
                .chain(a.args.iter())
                .chain(a.kwonlyargs.iter())
            {
                if self.single_assign_locals.contains(&p.arg)
                    && let Some(ann) = p.annotation.as_deref()
                    && let Some(cls) = self.mod_lowerer.resolve_native_class_expr(ann)
                {
                    self.stub_local_instances.insert(p.arg, cls);
                    if !self.ptr_mutated_locals.contains(&p.arg)
                        && let Some(&(loc, false)) = self.sym_locals.get(&p.arg)
                    {
                        let obj_v = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                        self.cache_native_local_ptr(p.arg, obj_v);
                    }
                }
            }
        }
    }

    pub(super) fn cache_native_local_ptr(&mut self, sym: SymbolId, obj_val: ValueId) {
        let ptr_box = self.emit(IrType::Dyn, IrOp::GetAttr(obj_val, "_ptr".to_owned()));
        self.check_exc();
        let ptr_i64 = self.emit(IrType::Int64, IrOp::UnboxInt(ptr_box));
        self.check_exc();
        let idx = self.temp_counter;
        self.temp_counter += 1;
        let ptr_loc =
            self.func
                .new_local(format!("__nptr_{idx}"), IrType::Int64, None, false, false);
        self.emit(IrType::Dyn, IrOp::StoreLocal(ptr_loc, ptr_i64));
        self.stub_local_ptr_cache.insert(sym, ptr_loc);
    }

    pub(super) fn record_native_local_ctor(&mut self, target: &Expr, rhs: &Expr, val: ValueId) {
        if self.mod_lowerer.stubs.is_empty() {
            return;
        }
        let Expr::Name(n) = target else {
            return;
        };
        if !self.single_assign_locals.contains(&n.id) {
            return;
        }
        if !matches!(
            self.mod_lowerer.sema.classify(self.scope_id, n.id),
            VarClassification::Local
        ) {
            return;
        }
        let Expr::Call(call) = rhs else {
            return;
        };
        let Some(cls) = self.mod_lowerer.resolve_native_class_expr(&call.func) else {
            return;
        };
        self.stub_local_instances.insert(n.id, cls);
        if !self.ptr_mutated_locals.contains(&n.id) {
            self.cache_native_local_ptr(n.id, val);
        }
    }

    pub(super) fn finish(mut self) -> IrFunction {
        if !self.is_terminated() {
            let none = self.emit(IrType::Dyn, IrOp::ConstNone);
            self.terminate(Terminator::Return(none));
        }
        if self.track_frame_locals {
            let locals: Vec<FrameLocalDesc> = self
                .func
                .locals
                .iter()
                .filter(|d| !d.name.starts_with("__"))
                .map(|d| FrameLocalDesc {
                    local_id: d.id,
                    name: d.name.clone(),
                    is_cell: d.is_cell,
                })
                .collect();
            self.func.frame_layout = Some(FrameLayout { locals });
        }
        self.func
    }

    #[inline]
    pub(super) fn emit(&mut self, ty: IrType, op: IrOp) -> ValueId {
        self.func.emit(self.cur_bb, ty, op)
    }

    #[inline]
    pub(super) fn emit_none(&mut self) -> ValueId {
        self.emit(IrType::Dyn, IrOp::ConstNone)
    }

    #[inline]
    pub(super) fn emit_boxed_int(&mut self, n: i64) -> ValueId {
        let raw = self.emit(IrType::Int64, IrOp::ConstInt(n));
        self.emit(IrType::Dyn, IrOp::BoxInt(raw))
    }

    #[inline]
    pub(super) fn emit_boxed_float(&mut self, f: f64) -> ValueId {
        let raw = self.emit(IrType::Float64, IrOp::ConstFloat(f));
        self.emit(IrType::Dyn, IrOp::BoxFloat(raw))
    }

    #[inline]
    pub(super) fn emit_boxed_bool(&mut self, b: bool) -> ValueId {
        let raw = self.emit(IrType::Bool, IrOp::ConstBool(b));
        self.emit(IrType::Dyn, IrOp::BoxBool(raw))
    }

    #[inline]
    pub(super) fn new_block(&mut self) -> BlockId {
        self.func.new_block()
    }

    #[inline]
    pub(super) fn is_terminated(&self) -> bool {
        self.func.is_terminated(self.cur_bb)
    }

    #[inline]
    pub(super) fn terminate(&mut self, term: Terminator) {
        self.func.terminate(self.cur_bb, term);
    }

    pub(super) fn new_temp_local(&mut self, prefix: &str) -> LocalId {
        let n = self.temp_counter;
        self.temp_counter = self.temp_counter.saturating_add(1);
        self.func
            .new_local(format!("__{prefix}_{n}"), IrType::Dyn, None, false, false)
    }

    #[inline]
    pub(super) fn active_exc_target(&self) -> BlockId {
        self.exc_stack.last().copied().unwrap_or(self.unwind_bb)
    }

    /// Checks for a pending runtime exception and branches to the active handler or unwind block.
    pub(super) fn check_exc(&mut self) {
        if self.is_terminated() {
            return;
        }
        let has_exc = self.emit(IrType::Bool, IrOp::CheckExc);
        let cont_bb = self.new_block();
        let target = self.active_exc_target();
        self.terminate(Terminator::branch(has_exc, target, cont_bb));
        self.cur_bb = cont_bb;
    }

    /// Initializes parameters, local variable slots, cell wrappers, and free-variable cells
    /// for a function/lambda/comprehension/class scope.
    pub(super) fn init_scope_locals(&mut self, args: Option<&Arguments>) {
        let scope = self.mod_lowerer.sema.scope(self.scope_id).clone();

        // 1. Collect parameter list in canonical order:
        //    [posonlyargs..., args..., kwonlyargs..., vararg?, kwarg?]
        let mut param_syms: Vec<(SymbolId, Option<IrType>)> = Vec::new();
        if let Some(a) = args {
            for p in a
                .posonlyargs
                .iter()
                .chain(a.args.iter())
                .chain(a.kwonlyargs.iter())
                .chain(a.vararg.iter().map(AsRef::as_ref))
                .chain(a.kwarg.iter().map(AsRef::as_ref))
            {
                let ann_ty = p
                    .annotation
                    .as_deref()
                    .and_then(|e| parse_type_hint(e, self.mod_lowerer.interner));
                param_syms.push((p.arg, ann_ty));
            }
            self.func.kwonly_count = u32::try_from(a.kwonlyargs.len()).unwrap_or(0);
            self.func.has_vararg = a.vararg.is_some();
            self.func.has_kwarg = a.kwarg.is_some();
        }

        let cell_set: FxHashSet<SymbolId> = scope.cell_vars.iter().copied().collect();
        let mut param_set: FxHashSet<SymbolId> = FxHashSet::default();

        for (idx, (sym, ann_ty)) in param_syms.iter().enumerate() {
            let name = self.mod_lowerer.interner.resolve(*sym).to_owned();
            let is_cell = cell_set.contains(sym);
            self.func.param_types.push(IrType::Dyn);
            self.func.param_names.push(name.clone());
            let loc = self
                .func
                .new_local(name.clone(), IrType::Dyn, *ann_ty, true, is_cell);
            let pval = self.emit(
                IrType::Dyn,
                IrOp::Param(u32::try_from(idx).unwrap_or(u32::MAX)),
            );
            if is_cell {
                let cell = self.emit(IrType::Dyn, IrOp::MakeCell(pval));
                self.emit(IrType::Dyn, IrOp::StoreLocal(loc, cell));
                if self.track_frame_locals {
                    self.emit(IrType::Dyn, IrOp::FrameSetLocal(name, cell));
                }
            } else {
                self.emit(IrType::Dyn, IrOp::StoreLocal(loc, pval));
                if self.track_frame_locals {
                    self.emit(IrType::Dyn, IrOp::FrameSetLocal(name, pval));
                }
            }
            self.sym_locals.insert(*sym, (loc, is_cell));
            param_set.insert(*sym);
        }

        // 2. Non-parameter local and cell variables in this scope.
        if scope.kind != ScopeKind::Module {
            for &sym in &scope.symbol_order {
                if param_set.contains(&sym) {
                    continue;
                }
                let Some(info) = scope.get(sym) else {
                    continue;
                };
                match info.classification {
                    VarClassification::Local => {
                        let name = self.mod_lowerer.interner.resolve(sym).to_owned();
                        let loc = self.func.new_local(name, IrType::Dyn, None, false, false);
                        self.sym_locals.insert(sym, (loc, false));
                    }
                    VarClassification::Cell => {
                        let name = self.mod_lowerer.interner.resolve(sym).to_owned();
                        let loc = self
                            .func
                            .new_local(name.clone(), IrType::Dyn, None, false, true);
                        let none = self.emit_none();
                        let cell = self.emit(IrType::Dyn, IrOp::MakeCell(none));
                        self.emit(IrType::Dyn, IrOp::StoreLocal(loc, cell));
                        if self.track_frame_locals {
                            self.emit(IrType::Dyn, IrOp::FrameSetLocal(name, cell));
                        }
                        self.sym_locals.insert(sym, (loc, true));
                    }
                    VarClassification::ClassAttr => {
                        let name = self.mod_lowerer.interner.resolve(sym).to_owned();
                        let loc = self.func.new_local(name, IrType::Dyn, None, false, false);
                        self.sym_locals.insert(sym, (loc, false));
                    }
                    _ => {}
                }
            }

            // 3. Free variables (including `nonlocal` and pass-through captures for inner scopes).
            self.func.free_var_count = u32::try_from(scope.free_vars.len()).unwrap_or(0);
            for (idx, &sym) in scope.free_vars.iter().enumerate() {
                let name = self.mod_lowerer.interner.resolve(sym).to_owned();
                let loc =
                    self.func
                        .new_local(format!("__free_{name}"), IrType::Dyn, None, false, true);
                let cell = self.emit(
                    IrType::Dyn,
                    IrOp::LoadClosureEnv(u32::try_from(idx).unwrap_or(u32::MAX)),
                );
                self.emit(IrType::Dyn, IrOp::StoreLocal(loc, cell));
                self.sym_locals.insert(sym, (loc, true));
            }
        }
    }

    // -----------------------------------------------------------------
    // Variable Read / Write / Delete
    // -----------------------------------------------------------------

    pub(super) fn load_symbol(&mut self, sym: SymbolId) -> ValueId {
        if let Some(&loc) = self.inline_loop_vars.get(&sym) {
            return self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
        }
        let class = self.mod_lowerer.sema.classify(self.scope_id, sym);
        match class {
            VarClassification::Local | VarClassification::Param => {
                if let Some(&(loc, is_cell)) = self.sym_locals.get(&sym) {
                    let v = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                    if is_cell {
                        return self.emit(IrType::Dyn, IrOp::LoadCell(v));
                    }
                    return v;
                }
            }
            VarClassification::Cell | VarClassification::Free | VarClassification::Nonlocal => {
                if let Some(&(loc, _)) = self.sym_locals.get(&sym) {
                    let cell = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                    return self.emit(IrType::Dyn, IrOp::LoadCell(cell));
                }
            }
            VarClassification::ClassAttr => {
                if self.class_assigned.contains(&sym)
                    && let Some(&(loc, _)) = self.sym_locals.get(&sym)
                {
                    return self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                }
            }
            VarClassification::GlobalExplicit | VarClassification::GlobalImplicit => {}
        }
        let name = self.mod_lowerer.interner.resolve(sym).to_owned();
        let v = self.emit(IrType::Dyn, IrOp::LoadGlobal(name));
        self.check_exc();
        v
    }

    pub(super) fn store_symbol(&mut self, sym: SymbolId, val: ValueId) {
        let class = self.mod_lowerer.sema.classify(self.scope_id, sym);
        match class {
            VarClassification::Local | VarClassification::Param => {
                if let Some(&(loc, is_cell)) = self.sym_locals.get(&sym) {
                    if is_cell {
                        let cell = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                        self.emit(IrType::Dyn, IrOp::StoreCell(cell, val));
                    } else {
                        self.emit(IrType::Dyn, IrOp::StoreLocal(loc, val));
                        if self.track_frame_locals {
                            let name = self.mod_lowerer.interner.resolve(sym).to_owned();
                            self.emit(IrType::Dyn, IrOp::FrameSetLocal(name, val));
                        }
                    }
                    return;
                }
            }
            VarClassification::Cell | VarClassification::Free | VarClassification::Nonlocal => {
                if let Some(&(loc, _)) = self.sym_locals.get(&sym) {
                    let cell = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                    self.emit(IrType::Dyn, IrOp::StoreCell(cell, val));
                    return;
                }
            }
            VarClassification::ClassAttr => {
                if let Some(&(loc, _)) = self.sym_locals.get(&sym) {
                    self.emit(IrType::Dyn, IrOp::StoreLocal(loc, val));
                    self.class_assigned.insert(sym);
                }
                if let Some(dict_loc) = self.class_dict {
                    let dict = self.emit(IrType::Dyn, IrOp::LoadLocal(dict_loc));
                    let key = self.emit(
                        IrType::Dyn,
                        IrOp::ConstStr(self.mod_lowerer.interner.resolve(sym).to_owned()),
                    );
                    self.emit(IrType::Dyn, IrOp::SetItem(dict, key, val));
                    self.check_exc();
                    return;
                }
            }
            VarClassification::GlobalExplicit | VarClassification::GlobalImplicit => {}
        }
        let name = self.mod_lowerer.interner.resolve(sym).to_owned();
        self.emit(IrType::Dyn, IrOp::StoreGlobal(name, val));
    }

    pub(super) fn delete_symbol(&mut self, sym: SymbolId) {
        let class = self.mod_lowerer.sema.classify(self.scope_id, sym);
        match class {
            VarClassification::Local | VarClassification::Param => {
                if let Some(&(loc, is_cell)) = self.sym_locals.get(&sym) {
                    let none = self.emit_none();
                    if is_cell {
                        let cell = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                        self.emit(IrType::Dyn, IrOp::StoreCell(cell, none));
                    } else {
                        self.emit(IrType::Dyn, IrOp::StoreLocal(loc, none));
                    }
                    return;
                }
            }
            VarClassification::Cell | VarClassification::Free | VarClassification::Nonlocal => {
                if let Some(&(loc, _)) = self.sym_locals.get(&sym) {
                    let none = self.emit_none();
                    let cell = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                    self.emit(IrType::Dyn, IrOp::StoreCell(cell, none));
                    return;
                }
            }
            VarClassification::ClassAttr => {
                self.class_assigned.remove(&sym);
                if let Some(dict_loc) = self.class_dict {
                    let dict = self.emit(IrType::Dyn, IrOp::LoadLocal(dict_loc));
                    let key = self.emit(
                        IrType::Dyn,
                        IrOp::ConstStr(self.mod_lowerer.interner.resolve(sym).to_owned()),
                    );
                    self.emit(IrType::Dyn, IrOp::DelItem(dict, key));
                    self.check_exc();
                    return;
                }
            }
            VarClassification::GlobalExplicit | VarClassification::GlobalImplicit => {}
        }
        let name = self.mod_lowerer.interner.resolve(sym).to_owned();
        self.emit(IrType::Dyn, IrOp::DelGlobal(name));
        self.check_exc();
    }

    /// Collects closure capture cell values from the current scope for a child scope.
    pub(super) fn collect_captures(&mut self, child_scope_id: ScopeId) -> Vec<ValueId> {
        let free_vars = self
            .mod_lowerer
            .sema
            .scope(child_scope_id)
            .free_vars
            .clone();
        let mut captures = Vec::with_capacity(free_vars.len());
        for sym in free_vars {
            if let Some(&(loc, true)) = self.sym_locals.get(&sym) {
                let cell = self.emit(IrType::Dyn, IrOp::LoadLocal(loc));
                captures.push(cell);
            } else {
                // Defensive fallback (e.g. PEP 695 TypeParam symbol or unresolved free var).
                let none = self.emit_none();
                let cell = self.emit(IrType::Dyn, IrOp::MakeCell(none));
                captures.push(cell);
            }
        }
        captures
    }

    // -----------------------------------------------------------------
    // Statements
    // -----------------------------------------------------------------
}
