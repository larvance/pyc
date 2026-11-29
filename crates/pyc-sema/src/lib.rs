//! Phase 2: Python lexical scoping, symbol tables, closure capture analysis (`Cell`/`Free`),
//! and CPython `symtable.c`-faithful semantic diagnostics.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ast::{
    Arguments, Comprehension, Expr, Mod, Pattern, Stmt, TypeParam,
};
use pyc_diagnostics::{Diagnostic, DiagnosticCode};
use pyc_source::{Interner, SymbolId, TextRange};

/// Compact handle identifying a lexical scope in [`SemanticModel`].
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct ScopeId(pub u32);

impl ScopeId {
    /// Root module scope (always `ScopeId(0)`).
    pub const MODULE: Self = Self(0);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Kind of Python lexical scope.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum ScopeKind {
    Module,
    Function,
    AsyncFunction,
    Lambda,
    Class,
    Comprehension,
    TypeParams,
}

impl ScopeKind {
    #[inline]
    pub const fn is_function_like(self) -> bool {
        matches!(
            self,
            Self::Function | Self::AsyncFunction | Self::Lambda | Self::Comprehension | Self::TypeParams
        )
    }
}

/// Resolved LEGB storage classification of a symbol within a scope.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum VarClassification {
    /// Function/comprehension local variable (un-captured).
    Local,
    /// Function/lambda parameter (un-captured).
    Param,
    /// Local or parameter captured by one or more nested scopes (requires heap cell).
    Cell,
    /// Variable captured from an enclosing function scope (read/written via cell).
    Free,
    /// Explicitly declared `global x`.
    GlobalExplicit,
    /// Module-level variable or implicit global/builtin reference.
    GlobalImplicit,
    /// Explicitly declared `nonlocal x` (also stored in `free_vars`).
    Nonlocal,
    /// Attribute defined directly inside a `class` body.
    ClassAttr,
}

/// Per-symbol usage and resolution metadata within a [`Scope`].
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct SymbolInfo {
    pub name: SymbolId,
    pub is_assigned: bool,
    pub is_referenced: bool,
    pub is_param: bool,
    pub is_global: bool,
    pub is_nonlocal: bool,
    pub is_imported: bool,
    pub is_annotated: bool,
    pub is_type_param: bool,
    pub first_assigned: Option<TextRange>,
    pub first_referenced: Option<TextRange>,
    pub classification: VarClassification,
    pub local_slot: Option<u32>,
}

impl SymbolInfo {
    fn new(name: SymbolId) -> Self {
        Self {
            name,
            is_assigned: false,
            is_referenced: false,
            is_param: false,
            is_global: false,
            is_nonlocal: false,
            is_imported: false,
            is_annotated: false,
            is_type_param: false,
            first_assigned: None,
            first_referenced: None,
            classification: VarClassification::GlobalImplicit,
            local_slot: None,
        }
    }

    #[inline]
    pub const fn is_local_binding(&self) -> bool {
        (self.is_assigned || self.is_param || self.is_imported || self.is_annotated || self.is_type_param)
            && !self.is_global
            && !self.is_nonlocal
    }
}

/// A single lexical scope and its resolved symbol table.
#[derive(Clone, Debug)]
pub struct Scope {
    pub id: ScopeId,
    pub parent: Option<ScopeId>,
    pub kind: ScopeKind,
    pub name: Option<SymbolId>,
    pub range: TextRange,
    pub symbols: FxHashMap<SymbolId, SymbolInfo>,
    pub symbol_order: Vec<SymbolId>,
    pub children: Vec<ScopeId>,
    pub cell_vars: Vec<SymbolId>,
    pub free_vars: Vec<SymbolId>,
    pub local_count: u32,
}

impl Scope {
    fn new(
        id: ScopeId,
        parent: Option<ScopeId>,
        kind: ScopeKind,
        name: Option<SymbolId>,
        range: TextRange,
    ) -> Self {
        Self {
            id,
            parent,
            kind,
            name,
            range,
            symbols: FxHashMap::default(),
            symbol_order: Vec::new(),
            children: Vec::new(),
            cell_vars: Vec::new(),
            free_vars: Vec::new(),
            local_count: 0,
        }
    }

    fn entry(&mut self, sym: SymbolId) -> &mut SymbolInfo {
        if !self.symbols.contains_key(&sym) {
            self.symbol_order.push(sym);
            self.symbols.insert(sym, SymbolInfo::new(sym));
        }
        // Safe: just ensured `sym` is present above.
        self.symbols
            .entry(sym)
            .or_insert_with(|| SymbolInfo::new(sym))
    }

    /// Looks up a symbol's metadata in this scope.
    #[inline]
    pub fn get(&self, sym: SymbolId) -> Option<&SymbolInfo> {
        self.symbols.get(&sym)
    }
}

/// Complete resolved semantic model for a parsed Python module.
#[derive(Clone, Debug)]
pub struct SemanticModel {
    pub scopes: Vec<Scope>,
    /// Maps AST node spans (`def`, `class`, `lambda`, comprehensions, `type`) to their `ScopeId`.
    pub node_scopes: FxHashMap<TextRange, ScopeId>,
    pub diagnostics: Vec<Diagnostic>,
}

impl SemanticModel {
    /// Returns `true` if any semantic error was emitted.
    pub fn has_errors(&self) -> bool {
        self.diagnostics.iter().any(Diagnostic::is_error)
    }

    /// Returns the [`Scope`] for `id`.
    #[inline]
    pub fn scope(&self, id: ScopeId) -> &Scope {
        &self.scopes[id.index()]
    }

    /// Returns the resolved classification of `sym` inside `scope_id`.
    pub fn classify(&self, scope_id: ScopeId, sym: SymbolId) -> VarClassification {
        self.scopes
            .get(scope_id.index())
            .and_then(|s| s.get(sym))
            .map(|info| info.classification)
            .unwrap_or(VarClassification::GlobalImplicit)
    }
}

/// Runs 2-pass Python lexical scope & closure analysis on `module`.
pub fn analyze(module: &Mod, interner: &Interner) -> SemanticModel {
    let mut analyzer = Analyzer {
        interner,
        scopes: Vec::with_capacity(16),
        node_scopes: FxHashMap::default(),
        diagnostics: Vec::new(),
        current: ScopeId::MODULE,
    };

    let root = analyzer.push_scope(None, ScopeKind::Module, None, TextRange::ZERO);
    analyzer.current = root;

    match module {
        Mod::Module(m) => {
            for stmt in &m.body {
                analyzer.visit_stmt(stmt);
            }
        }
        Mod::Interactive(m) => {
            for stmt in &m.body {
                analyzer.visit_stmt(stmt);
            }
        }
        Mod::Expression(m) => {
            analyzer.visit_expr(&m.body);
        }
        Mod::FunctionType(m) => {
            for arg in &m.argtypes {
                analyzer.visit_expr(arg);
            }
            analyzer.visit_expr(&m.returns);
        }
    }

    // Pass 2: bottom-up closure propagation (`Cell` / `Free` / `Local` / `Global` / `Nonlocal`).
    let empty_bound = FxHashSet::default();
    let empty_globals = FxHashSet::default();
    let _ = analyzer.analyze_block(ScopeId::MODULE, &empty_bound, &empty_globals);

    SemanticModel {
        scopes: analyzer.scopes,
        node_scopes: analyzer.node_scopes,
        diagnostics: analyzer.diagnostics,
    }
}

struct Analyzer<'a> {
    interner: &'a Interner,
    scopes: Vec<Scope>,
    node_scopes: FxHashMap<TextRange, ScopeId>,
    diagnostics: Vec<Diagnostic>,
    current: ScopeId,
}

impl<'a> Analyzer<'a> {
    fn push_scope(
        &mut self,
        parent: Option<ScopeId>,
        kind: ScopeKind,
        name: Option<SymbolId>,
        range: TextRange,
    ) -> ScopeId {
        let id = ScopeId(u32::try_from(self.scopes.len()).unwrap_or(u32::MAX));
        self.scopes.push(Scope::new(id, parent, kind, name, range));
        if let Some(p) = parent
            && let Some(ps) = self.scopes.get_mut(p.index())
        {
            ps.children.push(id);
        }
        id
    }

    #[inline]
    fn cur_scope_mut(&mut self) -> &mut Scope {
        &mut self.scopes[self.current.index()]
    }

    fn record_assign(&mut self, sym: SymbolId, range: TextRange) {
        let info = self.cur_scope_mut().entry(sym);
        info.is_assigned = true;
        if info.first_assigned.is_none() {
            info.first_assigned = Some(range);
        }
    }

    fn record_ref(&mut self, sym: SymbolId, range: TextRange) {
        let info = self.cur_scope_mut().entry(sym);
        info.is_referenced = true;
        if info.first_referenced.is_none() {
            info.first_referenced = Some(range);
        }
    }

    fn record_import(&mut self, sym: SymbolId, range: TextRange) {
        let info = self.cur_scope_mut().entry(sym);
        info.is_imported = true;
        info.is_assigned = true;
        if info.first_assigned.is_none() {
            info.first_assigned = Some(range);
        }
    }

    fn record_param(&mut self, sym: SymbolId, range: TextRange) {
        let info = self.cur_scope_mut().entry(sym);
        info.is_param = true;
        if info.first_assigned.is_none() {
            info.first_assigned = Some(range);
        }
    }

    fn record_walrus_target(&mut self, sym: SymbolId, range: TextRange) {
        // PEP 572: walrus inside a comprehension binds in the nearest non-comprehension enclosing scope!
        let mut target_scope = self.current;
        while self.scopes[target_scope.index()].kind == ScopeKind::Comprehension {
            // Also mark as referenced inside the comprehension so it propagates as free/global.
            let info = self.scopes[target_scope.index()].entry(sym);
            info.is_referenced = true;
            if info.first_referenced.is_none() {
                info.first_referenced = Some(range);
            }
            if let Some(parent) = self.scopes[target_scope.index()].parent {
                target_scope = parent;
            } else {
                break;
            }
        }
        let info = self.scopes[target_scope.index()].entry(sym);
        info.is_assigned = true;
        if info.first_assigned.is_none() {
            info.first_assigned = Some(range);
        }
    }

    // ------------------------------------------------------------------
    // Pass 1: AST declaration & reference collection
    // ------------------------------------------------------------------

    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDef(f) => {
                // Name binds in enclosing scope; decorators evaluate in enclosing scope.
                self.record_assign(f.name, f.name_range);
                for dec in &f.decorator_list {
                    self.visit_expr(dec);
                }

                let saved = self.current;
                // PEP 695: if `type_params` is non-empty, annotations & defaults evaluate inside a TypeParams scope.
                let fn_parent = if !f.type_params.is_empty() {
                    let tp_scope = self.push_scope(
                        Some(saved),
                        ScopeKind::TypeParams,
                        Some(f.name),
                        f.range,
                    );
                    self.current = tp_scope;
                    self.visit_type_params(&f.type_params);
                    tp_scope
                } else {
                    saved
                };

                // Defaults and annotations evaluate in enclosing/type-params scope (NOT function body scope).
                self.visit_arg_defaults_and_annotations(&f.args);
                if let Some(ret) = &f.returns {
                    self.visit_expr(ret);
                }

                let kind = if f.is_async {
                    ScopeKind::AsyncFunction
                } else {
                    ScopeKind::Function
                };
                let fn_scope = self.push_scope(Some(fn_parent), kind, Some(f.name), f.range);
                self.node_scopes.insert(f.range, fn_scope);
                self.current = fn_scope;
                self.register_arg_params(&f.args);
                for st in &f.body {
                    self.visit_stmt(st);
                }
                self.current = saved;
            }
            Stmt::ClassDef(c) => {
                self.record_assign(c.name, c.name_range);
                for dec in &c.decorator_list {
                    self.visit_expr(dec);
                }

                let saved = self.current;
                let cls_parent = if !c.type_params.is_empty() {
                    let tp_scope = self.push_scope(
                        Some(saved),
                        ScopeKind::TypeParams,
                        Some(c.name),
                        c.range,
                    );
                    self.current = tp_scope;
                    self.visit_type_params(&c.type_params);
                    tp_scope
                } else {
                    saved
                };

                for base in &c.bases {
                    self.visit_expr(base);
                }
                for kw in &c.keywords {
                    self.visit_expr(&kw.value);
                }

                let cls_scope = self.push_scope(Some(cls_parent), ScopeKind::Class, Some(c.name), c.range);
                self.node_scopes.insert(c.range, cls_scope);
                self.current = cls_scope;
                for st in &c.body {
                    self.visit_stmt(st);
                }
                self.current = saved;
            }
            Stmt::TypeAlias(ta) => {
                if let Expr::Name(n) = &*ta.name {
                    self.record_assign(n.id, n.range);
                }
                let saved = self.current;
                let tp_scope = self.push_scope(Some(saved), ScopeKind::TypeParams, None, ta.range);
                self.node_scopes.insert(ta.range, tp_scope);
                self.current = tp_scope;
                self.visit_type_params(&ta.type_params);
                self.visit_expr(&ta.value);
                self.current = saved;
            }
            Stmt::Assign(a) => {
                for target in &a.targets {
                    self.visit_target(target);
                }
                self.visit_expr(&a.value);
            }
            Stmt::AnnAssign(a) => {
                // Python PEP 526: simple `x: T` marks `x` as local even without `= value`!
                if a.simple
                    && let Expr::Name(n) = &*a.target
                {
                    let info = self.cur_scope_mut().entry(n.id);
                    info.is_annotated = true;
                    if a.value.is_some() {
                        info.is_assigned = true;
                        if info.first_assigned.is_none() {
                            info.first_assigned = Some(n.range);
                        }
                    }
                } else {
                    self.visit_target(&a.target);
                }
                self.visit_expr(&a.annotation);
                if let Some(val) = &a.value {
                    self.visit_expr(val);
                }
            }
            Stmt::AugAssign(a) => {
                // `x += 1` both references AND assigns `x`!
                self.visit_target(&a.target);
                if let Expr::Name(n) = &*a.target {
                    self.record_ref(n.id, n.range);
                }
                self.visit_expr(&a.value);
            }
            Stmt::Delete(d) => {
                for target in &d.targets {
                    self.visit_target(target);
                }
            }
            Stmt::For(f) => {
                self.visit_expr(&f.iter);
                self.visit_target(&f.target);
                for st in &f.body {
                    self.visit_stmt(st);
                }
                for st in &f.orelse {
                    self.visit_stmt(st);
                }
            }
            Stmt::While(w) => {
                self.visit_expr(&w.test);
                for st in &w.body {
                    self.visit_stmt(st);
                }
                for st in &w.orelse {
                    self.visit_stmt(st);
                }
            }
            Stmt::If(i) => {
                self.visit_expr(&i.test);
                for st in &i.body {
                    self.visit_stmt(st);
                }
                for st in &i.orelse {
                    self.visit_stmt(st);
                }
            }
            Stmt::With(w) => {
                for item in &w.items {
                    self.visit_expr(&item.context_expr);
                    if let Some(vars) = &item.optional_vars {
                        self.visit_target(vars);
                    }
                }
                for st in &w.body {
                    self.visit_stmt(st);
                }
            }
            Stmt::Match(m) => {
                self.visit_expr(&m.subject);
                for case in &m.cases {
                    self.visit_pattern(&case.pattern);
                    if let Some(guard) = &case.guard {
                        self.visit_expr(guard);
                    }
                    for st in &case.body {
                        self.visit_stmt(st);
                    }
                }
            }
            Stmt::Try(t) => {
                for st in &t.body {
                    self.visit_stmt(st);
                }
                for handler in &t.handlers {
                    if let Some(ty) = &handler.type_ {
                        self.visit_expr(ty);
                    }
                    if let Some(name) = handler.name {
                        self.record_assign(name, handler.name_range.unwrap_or(handler.range));
                    }
                    for st in &handler.body {
                        self.visit_stmt(st);
                    }
                }
                for st in &t.orelse {
                    self.visit_stmt(st);
                }
                for st in &t.finalbody {
                    self.visit_stmt(st);
                }
            }
            Stmt::Return(r) => {
                if let Some(v) = &r.value {
                    self.visit_expr(v);
                }
            }
            Stmt::Raise(r) => {
                if let Some(e) = &r.exc {
                    self.visit_expr(e);
                }
                if let Some(c) = &r.cause {
                    self.visit_expr(c);
                }
            }
            Stmt::Assert(a) => {
                self.visit_expr(&a.test);
                if let Some(m) = &a.msg {
                    self.visit_expr(m);
                }
            }
            Stmt::Import(imp) => {
                for alias in &imp.names {
                    if let Some(asname) = alias.asname {
                        self.record_import(asname, alias.range);
                    } else {
                        // `import a.b.c` binds top-level `a` (if no dot, binds exact symbol).
                        let full = self.interner.resolve(alias.name);
                        if let Some((top, _)) = full.split_once('.') {
                            if let Some(top_sym) = self.interner.get(top) {
                                self.record_import(top_sym, alias.range);
                            }
                        } else {
                            self.record_import(alias.name, alias.range);
                        }
                    }
                }
            }
            Stmt::ImportFrom(imp) => {
                for alias in &imp.names {
                    let sym = alias.asname.unwrap_or(alias.name);
                    if self.interner.resolve(sym) != "*" {
                        self.record_import(sym, alias.range);
                    }
                }
            }
            Stmt::Global(g) => {
                for &sym in &g.names {
                    let existing = self.scopes[self.current.index()].get(sym).cloned();
                    if let Some(info) = existing {
                        let name = self.interner.resolve(sym);
                        if info.is_param {
                            self.diagnostics.push(Diagnostic::error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("name '{name}' is parameter and global"),
                                g.range,
                            ));
                        } else if info.is_nonlocal {
                            self.diagnostics.push(Diagnostic::error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("name '{name}' is nonlocal and global"),
                                g.range,
                            ));
                        } else if info.is_assigned && !info.is_global {
                            self.diagnostics.push(Diagnostic::error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("name '{name}' is assigned to before global declaration"),
                                g.range,
                            ));
                        } else if info.is_referenced && !info.is_global {
                            self.diagnostics.push(Diagnostic::error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("name '{name}' is used prior to global declaration"),
                                g.range,
                            ));
                        }
                    }
                    self.cur_scope_mut().entry(sym).is_global = true;
                }
            }
            Stmt::Nonlocal(nl) => {
                if self.scopes[self.current.index()].kind == ScopeKind::Module {
                    self.diagnostics.push(Diagnostic::error(
                        DiagnosticCode::CompileSyntaxError,
                        "nonlocal declaration not allowed at module level",
                        nl.range,
                    ));
                    return;
                }
                for &sym in &nl.names {
                    let existing = self.scopes[self.current.index()].get(sym).cloned();
                    if let Some(info) = existing {
                        let name = self.interner.resolve(sym);
                        if info.is_param {
                            self.diagnostics.push(Diagnostic::error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("name '{name}' is parameter and nonlocal"),
                                nl.range,
                            ));
                        } else if info.is_global {
                            self.diagnostics.push(Diagnostic::error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("name '{name}' is nonlocal and global"),
                                nl.range,
                            ));
                        } else if info.is_assigned && !info.is_nonlocal {
                            self.diagnostics.push(Diagnostic::error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("name '{name}' is assigned to before nonlocal declaration"),
                                nl.range,
                            ));
                        } else if info.is_referenced && !info.is_nonlocal {
                            self.diagnostics.push(Diagnostic::error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("name '{name}' is used prior to nonlocal declaration"),
                                nl.range,
                            ));
                        }
                    }
                    self.cur_scope_mut().entry(sym).is_nonlocal = true;
                }
            }
            Stmt::Expr(e) => self.visit_expr(&e.value),
            Stmt::Pass(_) | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Error(_) => {}
        }
    }

    fn visit_type_params(&mut self, params: &[TypeParam]) {
        for tp in params {
            match tp {
                TypeParam::TypeVar(v) => {
                    let info = self.cur_scope_mut().entry(v.name);
                    info.is_type_param = true;
                    info.is_assigned = true;
                    if let Some(b) = &v.bound {
                        self.visit_expr(b);
                    }
                    if let Some(d) = &v.default_value {
                        self.visit_expr(d);
                    }
                }
                TypeParam::ParamSpec(v) => {
                    let info = self.cur_scope_mut().entry(v.name);
                    info.is_type_param = true;
                    info.is_assigned = true;
                    if let Some(d) = &v.default_value {
                        self.visit_expr(d);
                    }
                }
                TypeParam::TypeVarTuple(v) => {
                    let info = self.cur_scope_mut().entry(v.name);
                    info.is_type_param = true;
                    info.is_assigned = true;
                    if let Some(d) = &v.default_value {
                        self.visit_expr(d);
                    }
                }
            }
        }
    }

    fn visit_arg_defaults_and_annotations(&mut self, args: &Arguments) {
        for a in args
            .posonlyargs
            .iter()
            .chain(args.args.iter())
            .chain(args.vararg.iter().map(AsRef::as_ref))
            .chain(args.kwonlyargs.iter())
            .chain(args.kwarg.iter().map(AsRef::as_ref))
        {
            if let Some(ann) = &a.annotation {
                self.visit_expr(ann);
            }
        }
        for d in &args.defaults {
            self.visit_expr(d);
        }
        for d in args.kw_defaults.iter().flatten() {
            self.visit_expr(d);
        }
    }

    fn register_arg_params(&mut self, args: &Arguments) {
        for a in args
            .posonlyargs
            .iter()
            .chain(args.args.iter())
            .chain(args.vararg.iter().map(AsRef::as_ref))
            .chain(args.kwonlyargs.iter())
            .chain(args.kwarg.iter().map(AsRef::as_ref))
        {
            self.record_param(a.arg, a.range);
        }
    }

    fn visit_target(&mut self, expr: &Expr) {
        match expr {
            Expr::Name(n) => self.record_assign(n.id, n.range),
            Expr::Tuple(t) => {
                for elt in &t.elts {
                    self.visit_target(elt);
                }
            }
            Expr::List(l) => {
                for elt in &l.elts {
                    self.visit_target(elt);
                }
            }
            Expr::Starred(s) => self.visit_target(&s.value),
            Expr::Attribute(a) => self.visit_expr(&a.value),
            Expr::Subscript(s) => {
                self.visit_expr(&s.value);
                self.visit_expr(&s.slice);
            }
            other => self.visit_expr(other),
        }
    }

    fn visit_pattern(&mut self, pat: &Pattern) {
        match pat {
            Pattern::MatchValue(p) => self.visit_expr(&p.value),
            Pattern::MatchSingleton(_) => {}
            Pattern::MatchStar(p) => {
                if let Some(name) = p.name {
                    self.record_assign(name, p.range);
                }
            }
            Pattern::MatchAs(p) => {
                if let Some(inner) = &p.pattern {
                    self.visit_pattern(inner);
                }
                if let Some(name) = p.name {
                    self.record_assign(name, p.range);
                }
            }
            Pattern::MatchSequence(p) => {
                for sub in &p.patterns {
                    self.visit_pattern(sub);
                }
            }
            Pattern::MatchMapping(p) => {
                for k in &p.keys {
                    self.visit_expr(k);
                }
                for sub in &p.patterns {
                    self.visit_pattern(sub);
                }
                if let Some(rest) = p.rest {
                    self.record_assign(rest, p.range);
                }
            }
            Pattern::MatchClass(p) => {
                self.visit_expr(&p.cls);
                for sub in &p.patterns {
                    self.visit_pattern(sub);
                }
                for sub in &p.kwd_patterns {
                    self.visit_pattern(sub);
                }
            }
            Pattern::MatchOr(p) => {
                for sub in &p.patterns {
                    self.visit_pattern(sub);
                }
            }
        }
    }

    fn visit_comprehension(
        &mut self,
        range: TextRange,
        generators: &[Comprehension],
        visit_body: impl FnOnce(&mut Self),
    ) {
        // Outermost iterable evaluates in the ENCLOSING scope!
        if let Some(first) = generators.first() {
            self.visit_expr(&first.iter);
        }

        let saved = self.current;
        let comp_scope = self.push_scope(Some(saved), ScopeKind::Comprehension, None, range);
        self.node_scopes.insert(range, comp_scope);
        self.current = comp_scope;

        for (i, comp) in generators.iter().enumerate() {
            self.visit_target(&comp.target);
            if i > 0 {
                self.visit_expr(&comp.iter);
            }
            for cond in &comp.ifs {
                self.visit_expr(cond);
            }
        }
        visit_body(self);

        self.current = saved;
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Name(n) => self.record_ref(n.id, n.range),
            Expr::NamedExpr(ne) => {
                self.visit_expr(&ne.value);
                if let Expr::Name(n) = &*ne.target {
                    self.record_walrus_target(n.id, n.range);
                }
            }
            Expr::Lambda(lam) => {
                self.visit_arg_defaults_and_annotations(&lam.args);
                let saved = self.current;
                let lam_scope = self.push_scope(Some(saved), ScopeKind::Lambda, None, lam.range);
                self.node_scopes.insert(lam.range, lam_scope);
                self.current = lam_scope;
                self.register_arg_params(&lam.args);
                self.visit_expr(&lam.body);
                self.current = saved;
            }
            Expr::ListComp(c) => {
                self.visit_comprehension(c.range, &c.generators, |a| a.visit_expr(&c.elt));
            }
            Expr::SetComp(c) => {
                self.visit_comprehension(c.range, &c.generators, |a| a.visit_expr(&c.elt));
            }
            Expr::GeneratorExp(c) => {
                self.visit_comprehension(c.range, &c.generators, |a| a.visit_expr(&c.elt));
            }
            Expr::DictComp(c) => {
                self.visit_comprehension(c.range, &c.generators, |a| {
                    a.visit_expr(&c.key);
                    a.visit_expr(&c.value);
                });
            }
            Expr::BoolOp(e) => {
                for v in &e.values {
                    self.visit_expr(v);
                }
            }
            Expr::BinOp(e) => {
                self.visit_expr(&e.left);
                self.visit_expr(&e.right);
            }
            Expr::UnaryOp(e) => self.visit_expr(&e.operand),
            Expr::IfExp(e) => {
                self.visit_expr(&e.test);
                self.visit_expr(&e.body);
                self.visit_expr(&e.orelse);
            }
            Expr::Dict(e) => {
                for k in e.keys.iter().flatten() {
                    self.visit_expr(k);
                }
                for v in &e.values {
                    self.visit_expr(v);
                }
            }
            Expr::Set(e) => {
                for elt in &e.elts {
                    self.visit_expr(elt);
                }
            }
            Expr::Await(e) => self.visit_expr(&e.value),
            Expr::Yield(e) => {
                if let Some(v) = &e.value {
                    self.visit_expr(v);
                }
            }
            Expr::YieldFrom(e) => self.visit_expr(&e.value),
            Expr::Compare(e) => {
                self.visit_expr(&e.left);
                for c in &e.comparators {
                    self.visit_expr(c);
                }
            }
            Expr::Call(e) => {
                self.visit_expr(&e.func);
                for a in &e.args {
                    self.visit_expr(a);
                }
                for kw in &e.keywords {
                    self.visit_expr(&kw.value);
                }
            }
            Expr::FormattedValue(e) => {
                self.visit_expr(&e.value);
                if let Some(spec) = &e.format_spec {
                    self.visit_expr(spec);
                }
            }
            Expr::Interpolation(e) => {
                self.visit_expr(&e.value);
                if let Some(spec) = &e.format_spec {
                    self.visit_expr(spec);
                }
            }
            Expr::JoinedStr(e) => {
                for v in &e.values {
                    self.visit_expr(v);
                }
            }
            Expr::TemplateStr(e) => {
                for v in &e.values {
                    self.visit_expr(v);
                }
            }
            Expr::Attribute(e) => self.visit_expr(&e.value),
            Expr::Subscript(e) => {
                self.visit_expr(&e.value);
                self.visit_expr(&e.slice);
            }
            Expr::Starred(e) => self.visit_expr(&e.value),
            Expr::List(e) => {
                for elt in &e.elts {
                    self.visit_expr(elt);
                }
            }
            Expr::Tuple(e) => {
                for elt in &e.elts {
                    self.visit_expr(elt);
                }
            }
            Expr::Slice(e) => {
                if let Some(l) = &e.lower {
                    self.visit_expr(l);
                }
                if let Some(u) = &e.upper {
                    self.visit_expr(u);
                }
                if let Some(s) = &e.step {
                    self.visit_expr(s);
                }
            }
            Expr::BoolLiteral(_)
            | Expr::NoneLiteral(_)
            | Expr::EllipsisLiteral(_)
            | Expr::IntLiteral(_)
            | Expr::FloatLiteral(_)
            | Expr::ComplexLiteral(_)
            | Expr::StringLiteral(_)
            | Expr::BytesLiteral(_)
            | Expr::Error(_) => {}
        }
    }

    // ------------------------------------------------------------------
    // Pass 2: CPython `analyze_block` bottom-up LEGB + Cell/Free analysis
    // ------------------------------------------------------------------

    fn analyze_block(
        &mut self,
        scope_id: ScopeId,
        enclosing_bound: &FxHashSet<SymbolId>,
        enclosing_globals: &FxHashSet<SymbolId>,
    ) -> FxHashSet<SymbolId> {
        let kind = self.scopes[scope_id.index()].kind;
        let symbol_order = self.scopes[scope_id.index()].symbol_order.clone();
        let children = self.scopes[scope_id.index()].children.clone();
        let scope_range = self.scopes[scope_id.index()].range;

        let mut local_bindings = FxHashSet::default();
        let mut free_vars = FxHashSet::default();
        let mut globals = enclosing_globals.clone();

        // 1. Classify symbols local to this scope first.
        for &sym in &symbol_order {
            let info = self.scopes[scope_id.index()].symbols[&sym].clone();
            let class = if kind == ScopeKind::Module {
                if info.is_global {
                    VarClassification::GlobalExplicit
                } else {
                    VarClassification::GlobalImplicit
                }
            } else if info.is_global {
                globals.insert(sym);
                VarClassification::GlobalExplicit
            } else if info.is_nonlocal {
                if !enclosing_bound.contains(&sym) {
                    let name = self.interner.resolve(sym);
                    self.diagnostics.push(Diagnostic::error(
                        DiagnosticCode::CompileSyntaxError,
                        format!("no binding for nonlocal '{name}' found"),
                        info.first_assigned
                            .or(info.first_referenced)
                            .unwrap_or(scope_range),
                    ));
                }
                free_vars.insert(sym);
                VarClassification::Nonlocal
            } else if info.is_local_binding() {
                if kind == ScopeKind::Class {
                    VarClassification::ClassAttr
                } else {
                    local_bindings.insert(sym);
                    if info.is_param {
                        VarClassification::Param
                    } else {
                        VarClassification::Local
                    }
                }
            } else if enclosing_bound.contains(&sym) {
                free_vars.insert(sym);
                VarClassification::Free
            } else {
                VarClassification::GlobalImplicit
            };

            if let Some(entry) = self.scopes[scope_id.index()].symbols.get_mut(&sym) {
                entry.classification = class;
            }
        }

        // 2. Build `child_bound`: note Class scopes DO NOT expose their own attributes to child functions!
        let mut child_bound = enclosing_bound.clone();
        if kind != ScopeKind::Class && kind != ScopeKind::Module {
            for &sym in &local_bindings {
                child_bound.insert(sym);
            }
            for &sym in &globals {
                // Explicit `global x` in this scope masks enclosing locals for children only if global here.
                if self.scopes[scope_id.index()]
                    .get(sym)
                    .is_some_and(|i| i.is_global)
                {
                    child_bound.remove(&sym);
                }
            }
        }

        // 3. Recursively analyze child scopes and collect their free variables!
        let mut child_free = FxHashSet::default();
        for child_id in children {
            let cf = self.analyze_block(child_id, &child_bound, &globals);
            child_free.extend(cf);
        }

        // 4. Match child free variables against our local bindings -> promote to `Cell`!
        let mut cell_list = Vec::new();
        for &sym in &symbol_order {
            if local_bindings.contains(&sym) && child_free.contains(&sym) {
                if let Some(entry) = self.scopes[scope_id.index()].symbols.get_mut(&sym) {
                    entry.classification = VarClassification::Cell;
                }
                cell_list.push(sym);
            }
        }

        // Any remaining `child_free` not bound locally in this scope must pass through as OUR `free_vars`!
        for &sym in &child_free {
            if !local_bindings.contains(&sym)
                && enclosing_bound.contains(&sym)
                && !self.scopes[scope_id.index()]
                    .get(sym)
                    .is_some_and(|i| i.is_global)
            {
                free_vars.insert(sym);
            }
        }

        // 5. Assign deterministic local slots + cell_vars + free_vars lists.
        let mut free_list: Vec<SymbolId> = free_vars.iter().copied().collect();
        free_list.sort_by_key(|s| s.as_u32());

        let mut next_slot = 0u32;
        for &sym in &symbol_order {
            if let Some(entry) = self.scopes[scope_id.index()].symbols.get_mut(&sym)
                && matches!(
                    entry.classification,
                    VarClassification::Local | VarClassification::Param | VarClassification::Cell
                )
            {
                entry.local_slot = Some(next_slot);
                next_slot += 1;
            }
        }

        let sc = &mut self.scopes[scope_id.index()];
        sc.cell_vars = cell_list;
        sc.free_vars = free_list;
        sc.local_count = next_slot;

        free_vars
    }
}
