//! Phase 2: Python lexical scoping, symbol tables, closure capture analysis (`Cell`/`Free`),
//! and CPython `symtable.c`-faithful semantic diagnostics.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ast::{Arguments, Comprehension, Expr, Mod, Pattern, Stmt, TypeParam};
use pyc_diagnostics::{Diagnostic, DiagnosticCode};
use pyc_source::{Interner, SymbolId, TextRange};

mod analyzer;

#[allow(unused_imports)]
use analyzer::*;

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
            Self::Function
                | Self::AsyncFunction
                | Self::Lambda
                | Self::Comprehension
                | Self::TypeParams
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
        (self.is_assigned
            || self.is_param
            || self.is_imported
            || self.is_annotated
            || self.is_type_param)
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
