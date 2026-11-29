//! Two-tier post-parse syntax validator (`ValidationLevel::AstOnly` vs `ValidationLevel::CompileStrict`).

use rustc_hash::FxHashSet;

use pyc_ast::visit::{Visit, walk_expr, walk_mod, walk_pattern, walk_stmt, walk_type_param};
use pyc_ast::{
    Arguments, Expr, ExprContext, FutureFeatureLookup, HasRange, Mod, Pattern, Stmt, TypeParam,
    lookup_future_feature,
};
use pyc_diagnostics::{Diagnostic, DiagnosticCode};
use pyc_source::{Interner, PythonVersion, SymbolId, TextRange, ValidationLevel};

use crate::options::ParseOptions;

/// Runs Tier 1 (`AstOnly`) and optionally Tier 2 (`CompileStrict`) validation on a parsed AST.
pub(crate) fn validate_module(
    module: &Mod,
    interner: &Interner,
    options: ParseOptions,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut validator = Validator {
        interner,
        options,
        diagnostics,
        scopes: vec![ScopeState::module()],
        in_lazy_type_scope: None,
        starred_expr_allowed: false,
    };

    if let Mod::Module(m) = module
        && options.validation == ValidationLevel::CompileStrict
    {
        validator.validate_module_future_imports(&m.body);
    }

    validator.visit_mod(module);
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum ScopeKind {
    Module,
    Function { is_async: bool },
    Class,
    Comprehension,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum LazyScopeKind {
    Alias,
    ParamBound,
    ParamDefault,
}

#[derive(Clone, Debug)]
struct ScopeState {
    kind: ScopeKind,
    loop_depth: u32,
    finally_depth: u32,
    finally_loop_depth_stack: Vec<u32>,
    except_star_depth: u32,
    except_star_loop_depth_stack: Vec<u32>,
    params: FxHashSet<SymbolId>,
    globals: FxHashSet<SymbolId>,
    nonlocals: FxHashSet<SymbolId>,
    comp_targets: FxHashSet<SymbolId>,
}

impl ScopeState {
    fn new(kind: ScopeKind) -> Self {
        Self {
            kind,
            loop_depth: 0,
            finally_depth: 0,
            finally_loop_depth_stack: Vec::new(),
            except_star_depth: 0,
            except_star_loop_depth_stack: Vec::new(),
            params: FxHashSet::default(),
            globals: FxHashSet::default(),
            nonlocals: FxHashSet::default(),
            comp_targets: FxHashSet::default(),
        }
    }

    fn module() -> Self {
        Self::new(ScopeKind::Module)
    }
}

struct Validator<'a> {
    interner: &'a Interner,
    options: ParseOptions,
    diagnostics: &'a mut Vec<Diagnostic>,
    scopes: Vec<ScopeState>,
    in_lazy_type_scope: Option<LazyScopeKind>,
    starred_expr_allowed: bool,
}

impl<'a> Validator<'a> {
    #[inline]
    fn is_strict(&self) -> bool {
        self.options.validation == ValidationLevel::CompileStrict
    }

    #[inline]
    fn scope(&self) -> &ScopeState {
        // `scopes` is always initialized with at least the module root scope.
        static FALLBACK: ScopeKind = ScopeKind::Module;
        let _ = FALLBACK;
        &self.scopes[self.scopes.len().saturating_sub(1)]
    }

    #[inline]
    fn scope_mut(&mut self) -> &mut ScopeState {
        let idx = self.scopes.len().saturating_sub(1);
        &mut self.scopes[idx]
    }

    fn error(&mut self, code: DiagnosticCode, msg: impl Into<String>, range: TextRange) {
        self.diagnostics.push(Diagnostic::error(code, msg, range));
    }

    fn version_error(&mut self, feature: &str, min_version: PythonVersion, range: TextRange) {
        self.diagnostics.push(Diagnostic::version_mismatch(
            feature,
            min_version,
            self.options.version,
            range,
        ));
    }

    fn in_any_function(&self) -> Option<bool> {
        for s in self.scopes.iter().rev() {
            match s.kind {
                ScopeKind::Function { is_async } => return Some(is_async),
                ScopeKind::Class | ScopeKind::Module => return None,
                ScopeKind::Comprehension => continue,
            }
        }
        None
    }

    fn collect_param_names(args: &Arguments) -> FxHashSet<SymbolId> {
        let mut seen = FxHashSet::default();
        let all_args = args
            .posonlyargs
            .iter()
            .chain(args.args.iter())
            .chain(args.vararg.iter().map(AsRef::as_ref))
            .chain(args.kwonlyargs.iter())
            .chain(args.kwarg.iter().map(AsRef::as_ref));

        for arg in all_args {
            seen.insert(arg.arg);
        }
        seen
    }

    fn validate_module_future_imports(&mut self, body: &[Stmt]) {
        let mut allowed = true;
        let mut seen_docstring = false;
        for stmt in body {
            match stmt {
                Stmt::Expr(e)
                    if allowed && !seen_docstring && matches!(*e.value, Expr::StringLiteral(_)) =>
                {
                    seen_docstring = true;
                }
                Stmt::ImportFrom(imp)
                    if imp.level == 0
                        && imp
                            .module
                            .is_some_and(|m| self.interner.resolve(m) == "__future__") =>
                {
                    if !allowed {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "from __future__ imports must occur at the beginning of the file",
                            imp.range,
                        );
                    }
                    // Pre-3.14 checked unknown future features at compile-time (3.14 checked at parse-time).
                    if !self.options.version.checks_future_import_at_parse_time() {
                        for alias in &imp.names {
                            let feat = self.interner.resolve(alias.name);
                            match lookup_future_feature(feat) {
                                FutureFeatureLookup::Known { min_version, .. }
                                    if self.options.version < min_version =>
                                {
                                    self.error(
                                        DiagnosticCode::CompileSyntaxError,
                                        format!("future feature {feat} is not defined"),
                                        alias.range,
                                    );
                                }
                                FutureFeatureLookup::BracesEasterEgg => {
                                    self.error(
                                        DiagnosticCode::CompileSyntaxError,
                                        "not a chance",
                                        alias.range,
                                    );
                                }
                                FutureFeatureLookup::Unknown => {
                                    self.error(
                                        DiagnosticCode::CompileSyntaxError,
                                        format!("future feature {feat} is not defined"),
                                        alias.range,
                                    );
                                }
                                FutureFeatureLookup::Known { .. } => {}
                            }
                        }
                    }
                }
                _ => {
                    allowed = false;
                }
            }
        }
    }

    fn validate_type_params(&mut self, params: &'a [TypeParam]) {
        let mut seen_default = false;
        let mut seen_names = FxHashSet::default();
        for tp in params {
            let (name, has_default, range) = match tp {
                TypeParam::TypeVar(v) => (v.name, v.default_value.is_some(), v.range),
                TypeParam::ParamSpec(v) => (v.name, v.default_value.is_some(), v.range),
                TypeParam::TypeVarTuple(v) => (v.name, v.default_value.is_some(), v.range),
            };
            if self.is_strict() {
                if !seen_names.insert(name) {
                    let s = self.interner.resolve(name);
                    self.error(
                        DiagnosticCode::CompileSyntaxError,
                        format!("duplicate type parameter '{s}'"),
                        range,
                    );
                }
                if has_default {
                    seen_default = true;
                } else if seen_default {
                    let s = self.interner.resolve(name);
                    self.error(
                        DiagnosticCode::CompileSyntaxError,
                        format!(
                            "type parameter '{s}' without a default follows type parameter with a default"
                        ),
                        range,
                    );
                }
            }

            // Visit bound and default inside lazy scope checks.
            match tp {
                TypeParam::TypeVar(v) => {
                    if let Some(bound) = &v.bound {
                        let prev = self.in_lazy_type_scope.replace(LazyScopeKind::ParamBound);
                        self.visit_expr(bound);
                        self.in_lazy_type_scope = prev;
                    }
                    if let Some(def) = &v.default_value {
                        let prev = self.in_lazy_type_scope.replace(LazyScopeKind::ParamDefault);
                        self.visit_expr(def);
                        self.in_lazy_type_scope = prev;
                    }
                }
                TypeParam::ParamSpec(v) => {
                    if let Some(def) = &v.default_value {
                        let prev = self.in_lazy_type_scope.replace(LazyScopeKind::ParamDefault);
                        self.visit_expr(def);
                        self.in_lazy_type_scope = prev;
                    }
                }
                TypeParam::TypeVarTuple(v) => {
                    if let Some(def) = &v.default_value {
                        let prev = self.in_lazy_type_scope.replace(LazyScopeKind::ParamDefault);
                        let prev_star = self.starred_expr_allowed;
                        self.starred_expr_allowed = true;
                        self.visit_expr(def);
                        self.starred_expr_allowed = prev_star;
                        self.in_lazy_type_scope = prev;
                    }
                }
            }
        }
    }

    fn validate_pattern_compile(&mut self, pat: &Pattern) -> FxHashSet<SymbolId> {
        let mut bound = FxHashSet::default();
        self.collect_pattern_bindings(pat, &mut bound);
        bound
    }

    fn collect_pattern_bindings(&mut self, pat: &Pattern, bound: &mut FxHashSet<SymbolId>) {
        match pat {
            Pattern::MatchValue(p) => {
                if matches!(*p.value, Expr::JoinedStr(_) | Expr::TemplateStr(_)) {
                    self.error(
                        DiagnosticCode::CompileSyntaxError,
                        "patterns may only match literals and attribute lookups (cannot use f-string/t-string)",
                        p.range,
                    );
                }
            }
            Pattern::MatchSingleton(_) => {}
            Pattern::MatchStar(p) => {
                if let Some(name) = p.name
                    && !bound.insert(name)
                {
                    let s = self.interner.resolve(name);
                    self.error(
                        DiagnosticCode::CompileSyntaxError,
                        format!("multiple assignments to name '{s}' in pattern"),
                        p.range,
                    );
                }
            }
            Pattern::MatchAs(p) => {
                if let Some(inner) = &p.pattern {
                    self.collect_pattern_bindings(inner, bound);
                }
                if let Some(name) = p.name
                    && !bound.insert(name)
                {
                    let s = self.interner.resolve(name);
                    self.error(
                        DiagnosticCode::CompileSyntaxError,
                        format!("multiple assignments to name '{s}' in pattern"),
                        p.range,
                    );
                }
            }
            Pattern::MatchSequence(p) => {
                for sub in &p.patterns {
                    self.collect_pattern_bindings(sub, bound);
                }
            }
            Pattern::MatchMapping(p) => {
                for key in &p.keys {
                    if matches!(key, Expr::JoinedStr(_) | Expr::TemplateStr(_)) {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "mapping pattern keys cannot be f-strings or t-strings",
                            key.range(),
                        );
                    }
                }
                for sub in &p.patterns {
                    self.collect_pattern_bindings(sub, bound);
                }
                if let Some(rest) = p.rest
                    && !bound.insert(rest)
                {
                    let s = self.interner.resolve(rest);
                    self.error(
                        DiagnosticCode::CompileSyntaxError,
                        format!("multiple assignments to name '{s}' in pattern"),
                        p.range,
                    );
                }
            }
            Pattern::MatchClass(p) => {
                for sub in &p.patterns {
                    self.collect_pattern_bindings(sub, bound);
                }
                let mut seen_attrs = FxHashSet::default();
                for (&attr, sub) in p.kwd_attrs.iter().zip(p.kwd_patterns.iter()) {
                    if !seen_attrs.insert(attr) {
                        let s = self.interner.resolve(attr);
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            format!("got multiple sub-patterns for attribute '{s}'"),
                            sub.range(),
                        );
                    }
                    self.collect_pattern_bindings(sub, bound);
                }
            }
            Pattern::MatchOr(p) => {
                let mut expected: Option<FxHashSet<SymbolId>> = None;
                let last_idx = p.patterns.len().saturating_sub(1);
                for (i, alt) in p.patterns.iter().enumerate() {
                    if i < last_idx && is_irrefutable_pattern(alt) {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "irrefutable pattern makes remaining patterns unreachable",
                            alt.range(),
                        );
                    }
                    let mut alt_bound = FxHashSet::default();
                    self.collect_pattern_bindings(alt, &mut alt_bound);
                    if let Some(exp) = &expected {
                        if *exp != alt_bound {
                            self.error(
                                DiagnosticCode::CompileSyntaxError,
                                "alternative patterns bind different names",
                                alt.range(),
                            );
                        }
                    } else {
                        expected = Some(alt_bound);
                    }
                }
                if let Some(exp) = expected {
                    for sym in exp {
                        if !bound.insert(sym) {
                            let s = self.interner.resolve(sym);
                            self.error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("multiple assignments to name '{s}' in pattern"),
                                p.range,
                            );
                        }
                    }
                }
            }
        }
    }

    fn validate_comprehension(
        &mut self,
        generators: &'a [pyc_ast::Comprehension],
        visit_elts: impl FnOnce(&mut Self),
    ) {
        // Outermost iterable is evaluated in the ENCLOSING scope (PEP 572 forbids walrus here in strict mode).
        if let Some(first) = generators.first() {
            if self.is_strict() {
                self.check_no_walrus_in_comp_iter(&first.iter);
            }
            self.visit_expr(&first.iter);
        }

        let mut comp_scope = ScopeState::new(ScopeKind::Comprehension);
        for comp in generators {
            collect_target_names(&comp.target, &mut comp_scope.comp_targets);
        }
        self.scopes.push(comp_scope);

        for (i, comp) in generators.iter().enumerate() {
            self.visit_expr(&comp.target);
            if i > 0 {
                self.visit_expr(&comp.iter);
            }
            for cond in &comp.ifs {
                self.visit_expr(cond);
            }
        }
        visit_elts(self);

        self.scopes.pop();
    }

    fn check_no_walrus_in_comp_iter(&mut self, expr: &Expr) {
        struct WalrusFinder<'a> {
            found: Option<TextRange>,
            _marker: std::marker::PhantomData<&'a ()>,
        }
        impl<'a> Visit<'a> for WalrusFinder<'a> {
            fn visit_expr(&mut self, expr: &'a Expr) {
                if self.found.is_some() {
                    return;
                }
                if let Expr::NamedExpr(ne) = expr {
                    self.found = Some(ne.range);
                    return;
                }
                walk_expr(self, expr);
            }
        }
        let mut finder = WalrusFinder {
            found: None,
            _marker: std::marker::PhantomData,
        };
        finder.visit_expr(expr);
        if let Some(r) = finder.found {
            self.error(
                DiagnosticCode::CompileSyntaxError,
                "assignment expression cannot be used in a comprehension iterable expression",
                r,
            );
        }
    }
}

impl<'a> Visit<'a> for Validator<'a> {
    fn visit_mod(&mut self, node: &'a Mod) {
        walk_mod(self, node);
    }

    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::FunctionDef(f) => {
                for dec in &f.decorator_list {
                    self.visit_expr(dec);
                }
                self.validate_type_params(&f.type_params);
                let params = Self::collect_param_names(&f.args);
                self.visit_arguments(&f.args);
                if let Some(ret) = &f.returns {
                    self.visit_expr(ret);
                }
                let mut fn_scope = ScopeState::new(ScopeKind::Function {
                    is_async: f.is_async,
                });
                fn_scope.params = params;
                self.scopes.push(fn_scope);
                for st in &f.body {
                    self.visit_stmt(st);
                }
                self.scopes.pop();
            }
            Stmt::ClassDef(c) => {
                for dec in &c.decorator_list {
                    self.visit_expr(dec);
                }
                self.validate_type_params(&c.type_params);
                for base in &c.bases {
                    let prev = self.starred_expr_allowed;
                    self.starred_expr_allowed = true;
                    self.visit_expr(base);
                    self.starred_expr_allowed = prev;
                }
                for kw in &c.keywords {
                    self.visit_keyword(kw);
                }
                self.scopes.push(ScopeState::new(ScopeKind::Class));
                for st in &c.body {
                    self.visit_stmt(st);
                }
                self.scopes.pop();
            }
            Stmt::TypeAlias(ta) => {
                self.validate_type_params(&ta.type_params);
                let prev = self.in_lazy_type_scope.replace(LazyScopeKind::Alias);
                self.visit_expr(&ta.value);
                self.in_lazy_type_scope = prev;
            }
            Stmt::For(f) => {
                if self.is_strict() && f.is_async && self.in_any_function() != Some(true) {
                    self.error(
                        DiagnosticCode::CompileSyntaxError,
                        "'async for' outside async function",
                        f.range,
                    );
                }
                self.visit_expr(&f.target);
                self.visit_expr(&f.iter);
                self.scope_mut().loop_depth += 1;
                for st in &f.body {
                    self.visit_stmt(st);
                }
                self.scope_mut().loop_depth -= 1;
                for st in &f.orelse {
                    self.visit_stmt(st);
                }
            }
            Stmt::While(w) => {
                self.visit_expr(&w.test);
                self.scope_mut().loop_depth += 1;
                for st in &w.body {
                    self.visit_stmt(st);
                }
                self.scope_mut().loop_depth -= 1;
                for st in &w.orelse {
                    self.visit_stmt(st);
                }
            }
            Stmt::With(w) => {
                if self.is_strict() && w.is_async && self.in_any_function() != Some(true) {
                    self.error(
                        DiagnosticCode::CompileSyntaxError,
                        "'async with' outside async function",
                        w.range,
                    );
                }
                walk_stmt(self, stmt);
            }
            Stmt::Try(t) => {
                for st in &t.body {
                    self.visit_stmt(st);
                }
                for handler in &t.handlers {
                    if let Some(ty) = &handler.type_ {
                        self.visit_expr(ty);
                    }
                    if t.is_star {
                        let cur_loop = self.scope().loop_depth;
                        let sc = self.scope_mut();
                        sc.except_star_depth += 1;
                        sc.except_star_loop_depth_stack.push(cur_loop);
                    }
                    for st in &handler.body {
                        self.visit_stmt(st);
                    }
                    if t.is_star {
                        let sc = self.scope_mut();
                        sc.except_star_depth -= 1;
                        sc.except_star_loop_depth_stack.pop();
                    }
                }
                for st in &t.orelse {
                    self.visit_stmt(st);
                }
                if !t.finalbody.is_empty() {
                    let cur_loop = self.scope().loop_depth;
                    let sc = self.scope_mut();
                    sc.finally_depth += 1;
                    sc.finally_loop_depth_stack.push(cur_loop);
                    for st in &t.finalbody {
                        self.visit_stmt(st);
                    }
                    let sc = self.scope_mut();
                    sc.finally_depth -= 1;
                    sc.finally_loop_depth_stack.pop();
                }
            }
            Stmt::Return(r) => {
                if self.is_strict() {
                    if self.in_any_function().is_none() {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "'return' outside function",
                            r.range,
                        );
                    }
                    if self.scope().except_star_depth > 0 {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "'return' cannot appear in a 'except*' block",
                            r.range,
                        );
                    }
                    if self.scope().finally_depth > 0
                        && self.options.version.warns_control_flow_exiting_finally()
                    {
                        self.diagnostics.push(Diagnostic::syntax_warning(
                            DiagnosticCode::ControlFlowInFinallyWarning,
                            "'return' in a 'finally' block",
                            r.range,
                        ));
                    }
                }
                if let Some(val) = &r.value {
                    self.visit_expr(val);
                }
            }
            Stmt::Break(range) => {
                if self.is_strict() {
                    if self.scope().loop_depth == 0 {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "'break' outside loop",
                            *range,
                        );
                    } else {
                        if let Some(&es_loop) = self.scope().except_star_loop_depth_stack.last()
                            && self.scope().loop_depth == es_loop
                        {
                            self.error(
                                DiagnosticCode::CompileSyntaxError,
                                "'break' cannot appear in a 'except*' block",
                                *range,
                            );
                        }
                        if let Some(&fin_loop) = self.scope().finally_loop_depth_stack.last()
                            && self.scope().loop_depth == fin_loop
                            && self.options.version.warns_control_flow_exiting_finally()
                        {
                            self.diagnostics.push(Diagnostic::syntax_warning(
                                DiagnosticCode::ControlFlowInFinallyWarning,
                                "'break' in a 'finally' block",
                                *range,
                            ));
                        }
                    }
                }
            }
            Stmt::Continue(range) => {
                if self.is_strict() {
                    if self.scope().loop_depth == 0 {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "'continue' not properly in loop",
                            *range,
                        );
                    } else {
                        if let Some(&es_loop) = self.scope().except_star_loop_depth_stack.last()
                            && self.scope().loop_depth == es_loop
                        {
                            self.error(
                                DiagnosticCode::CompileSyntaxError,
                                "'continue' cannot appear in a 'except*' block",
                                *range,
                            );
                        }
                        if let Some(&fin_loop) = self.scope().finally_loop_depth_stack.last()
                            && self.scope().loop_depth == fin_loop
                        {
                            if !self.options.version.supports_continue_in_finally() {
                                self.version_error(
                                    "'continue' inside 'finally' block",
                                    PythonVersion::Py38,
                                    *range,
                                );
                            } else if self.options.version.warns_control_flow_exiting_finally() {
                                self.diagnostics.push(Diagnostic::syntax_warning(
                                    DiagnosticCode::ControlFlowInFinallyWarning,
                                    "'continue' in a 'finally' block",
                                    *range,
                                ));
                            }
                        }
                    }
                }
            }
            Stmt::ImportFrom(imp) => {
                if self.is_strict()
                    && self.scope().kind != ScopeKind::Module
                    && imp
                        .names
                        .iter()
                        .any(|a| self.interner.resolve(a.name) == "*")
                {
                    self.error(
                        DiagnosticCode::CompileSyntaxError,
                        "import * only allowed at module level",
                        imp.range,
                    );
                }
            }
            Stmt::Global(g) => {
                if self.is_strict() {
                    for &sym in &g.names {
                        if self.scope().params.contains(&sym) {
                            let s = self.interner.resolve(sym);
                            self.error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("name '{s}' is parameter and global"),
                                g.range,
                            );
                        }
                        if self.scope().nonlocals.contains(&sym) {
                            let s = self.interner.resolve(sym);
                            self.error(
                                DiagnosticCode::CompileSyntaxError,
                                format!("name '{s}' is nonlocal and global"),
                                g.range,
                            );
                        }
                        self.scope_mut().globals.insert(sym);
                    }
                }
            }
            Stmt::Nonlocal(nl) => {
                if self.is_strict() {
                    if self.scope().kind == ScopeKind::Module {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "nonlocal declaration not allowed at module level",
                            nl.range,
                        );
                    } else {
                        for &sym in &nl.names {
                            if self.scope().params.contains(&sym) {
                                let s = self.interner.resolve(sym);
                                self.error(
                                    DiagnosticCode::CompileSyntaxError,
                                    format!("name '{s}' is parameter and nonlocal"),
                                    nl.range,
                                );
                            }
                            if self.scope().globals.contains(&sym) {
                                let s = self.interner.resolve(sym);
                                self.error(
                                    DiagnosticCode::CompileSyntaxError,
                                    format!("name '{s}' is nonlocal and global"),
                                    nl.range,
                                );
                            }
                            self.scope_mut().nonlocals.insert(sym);
                        }
                    }
                }
            }
            Stmt::Match(m) => {
                self.visit_expr(&m.subject);
                for case in &m.cases {
                    if self.is_strict() {
                        let _ = self.validate_pattern_compile(&case.pattern);
                    }
                    self.visit_pattern(&case.pattern);
                    if let Some(guard) = &case.guard {
                        self.visit_expr(guard);
                    }
                    for st in &case.body {
                        self.visit_stmt(st);
                    }
                }
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Lambda(lam) => {
                let params = Self::collect_param_names(&lam.args);
                self.visit_arguments(&lam.args);
                let mut fn_scope = ScopeState::new(ScopeKind::Function { is_async: false });
                fn_scope.params = params;
                self.scopes.push(fn_scope);
                self.visit_expr(&lam.body);
                self.scopes.pop();
            }
            Expr::Call(c) => {
                self.visit_expr(&c.func);
                for arg in &c.args {
                    let prev = self.starred_expr_allowed;
                    self.starred_expr_allowed = true;
                    self.visit_expr(arg);
                    self.starred_expr_allowed = prev;
                }
                for kw in &c.keywords {
                    self.visit_keyword(kw);
                }
            }
            Expr::List(l) => {
                for elt in &l.elts {
                    if l.ctx == ExprContext::Load
                        && matches!(elt, Expr::Starred(_))
                        && !self.options.version.supports_pep448_unpacking()
                    {
                        self.version_error(
                            "Iterable unpacking '*' in list display (PEP 448)",
                            PythonVersion::Py35,
                            elt.range(),
                        );
                    }
                    let prev = self.starred_expr_allowed;
                    self.starred_expr_allowed = true;
                    self.visit_expr(elt);
                    self.starred_expr_allowed = prev;
                }
            }
            Expr::Tuple(t) => {
                for elt in &t.elts {
                    if t.ctx == ExprContext::Load
                        && t.parenthesized
                        && matches!(elt, Expr::Starred(_))
                        && !self.options.version.supports_pep448_unpacking()
                    {
                        self.version_error(
                            "Iterable unpacking '*' in tuple display (PEP 448)",
                            PythonVersion::Py35,
                            elt.range(),
                        );
                    }
                    let prev = self.starred_expr_allowed;
                    self.starred_expr_allowed = true;
                    self.visit_expr(elt);
                    self.starred_expr_allowed = prev;
                }
            }
            Expr::Set(s) => {
                for elt in &s.elts {
                    if matches!(elt, Expr::Starred(_))
                        && !self.options.version.supports_pep448_unpacking()
                    {
                        self.version_error(
                            "Iterable unpacking '*' in set display (PEP 448)",
                            PythonVersion::Py35,
                            elt.range(),
                        );
                    }
                    let prev = self.starred_expr_allowed;
                    self.starred_expr_allowed = true;
                    self.visit_expr(elt);
                    self.starred_expr_allowed = prev;
                }
            }
            Expr::Starred(s) => {
                if self.is_strict() && s.ctx == ExprContext::Load && !self.starred_expr_allowed {
                    self.error(
                        DiagnosticCode::CompileSyntaxError,
                        "can't use starred expression here",
                        s.range,
                    );
                }
                let prev = self.starred_expr_allowed;
                self.starred_expr_allowed = false;
                self.visit_expr(&s.value);
                self.starred_expr_allowed = prev;
            }
            Expr::ListComp(c) => {
                self.validate_comprehension(&c.generators, |v| v.visit_expr(&c.elt));
            }
            Expr::SetComp(c) => {
                self.validate_comprehension(&c.generators, |v| v.visit_expr(&c.elt));
            }
            Expr::GeneratorExp(c) => {
                self.validate_comprehension(&c.generators, |v| v.visit_expr(&c.elt));
            }
            Expr::DictComp(c) => {
                self.validate_comprehension(&c.generators, |v| {
                    v.visit_expr(&c.key);
                    v.visit_expr(&c.value);
                });
            }
            Expr::NamedExpr(ne) => {
                if self.is_strict() {
                    if self.in_lazy_type_scope.is_some() {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "named expression cannot be used in a type alias, TypeVar bound, or default",
                            ne.range,
                        );
                    }
                    if let Expr::Name(n) = &*ne.target {
                        for sc in self.scopes.iter().rev() {
                            if sc.kind == ScopeKind::Comprehension
                                && sc.comp_targets.contains(&n.id)
                            {
                                let name = self.interner.resolve(n.id);
                                self.error(
                                    DiagnosticCode::CompileSyntaxError,
                                    format!(
                                        "assignment expression cannot rebind comprehension iteration variable '{name}'"
                                    ),
                                    ne.range,
                                );
                                break;
                            }
                            if !matches!(sc.kind, ScopeKind::Comprehension) {
                                break;
                            }
                        }
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Yield(y) => {
                if self.is_strict() {
                    if self.in_lazy_type_scope.is_some() {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "yield expression cannot be used in a type alias, TypeVar bound, or default",
                            y.range,
                        );
                    } else if self.scope().kind == ScopeKind::Comprehension {
                        if self.options.version.forbids_yield_in_comprehensions() {
                            self.error(
                                DiagnosticCode::CompileSyntaxError,
                                "'yield' inside comprehension",
                                y.range,
                            );
                        } else if self.options.version == PythonVersion::Py37 {
                            self.diagnostics.push(Diagnostic::deprecation_warning(
                                DiagnosticCode::YieldInComprehensionWarning,
                                "'yield' inside comprehension is deprecated",
                                y.range,
                            ));
                        }
                    } else {
                        match self.in_any_function() {
                            None => self.error(
                                DiagnosticCode::CompileSyntaxError,
                                "'yield' outside function",
                                y.range,
                            ),
                            Some(true) if !self.options.version.supports_yield_in_async_def() => {
                                self.version_error(
                                    "'yield' inside 'async def' (PEP 525)",
                                    PythonVersion::Py36,
                                    y.range,
                                );
                            }
                            Some(_) => {}
                        }
                    }
                }
                walk_expr(self, expr);
            }
            Expr::YieldFrom(yf) => {
                if self.is_strict() {
                    if self.in_lazy_type_scope.is_some() {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "yield expression cannot be used in a type alias, TypeVar bound, or default",
                            yf.range,
                        );
                    } else if self.scope().kind == ScopeKind::Comprehension
                        && self.options.version.forbids_yield_in_comprehensions()
                    {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "'yield from' inside comprehension",
                            yf.range,
                        );
                    } else {
                        match self.in_any_function() {
                            None => self.error(
                                DiagnosticCode::CompileSyntaxError,
                                "'yield from' outside function",
                                yf.range,
                            ),
                            Some(true) => self.error(
                                DiagnosticCode::CompileSyntaxError,
                                "'yield from' inside async function",
                                yf.range,
                            ),
                            Some(false) => {}
                        }
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Await(aw) => {
                if self.is_strict() {
                    if self.in_lazy_type_scope.is_some() {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "await expression cannot be used in a type alias, TypeVar bound, or default",
                            aw.range,
                        );
                    } else if self.in_any_function() != Some(true)
                        && self.scope().kind != ScopeKind::Comprehension
                    {
                        self.error(
                            DiagnosticCode::CompileSyntaxError,
                            "'await' outside async function",
                            aw.range,
                        );
                    }
                }
                walk_expr(self, expr);
            }
            _ => {
                let prev = self.starred_expr_allowed;
                self.starred_expr_allowed = false;
                walk_expr(self, expr);
                self.starred_expr_allowed = prev;
            }
        }
    }

    fn visit_pattern(&mut self, pattern: &'a Pattern) {
        walk_pattern(self, pattern);
    }

    fn visit_type_param(&mut self, param: &'a TypeParam) {
        walk_type_param(self, param);
    }
}

fn collect_target_names(expr: &Expr, out: &mut FxHashSet<SymbolId>) {
    match expr {
        Expr::Name(n) => {
            out.insert(n.id);
        }
        Expr::Tuple(t) => {
            for elt in &t.elts {
                collect_target_names(elt, out);
            }
        }
        Expr::List(l) => {
            for elt in &l.elts {
                collect_target_names(elt, out);
            }
        }
        Expr::Starred(s) => collect_target_names(&s.value, out),
        _ => {}
    }
}

fn is_irrefutable_pattern(pat: &Pattern) -> bool {
    match pat {
        Pattern::MatchAs(p) => p.pattern.as_deref().is_none_or(is_irrefutable_pattern),
        Pattern::MatchOr(p) => p.patterns.iter().any(is_irrefutable_pattern),
        _ => false,
    }
}
