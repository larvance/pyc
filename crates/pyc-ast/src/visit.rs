//! Immutable and mutable AST visitor traits (`Visit` / `VisitMut`) and default walkers.

use crate::nodes::{
    Arg, Arguments, Comprehension, ExceptHandler, Expr, Keyword, MatchCase, Mod, Pattern, Stmt,
    TypeParam, WithItem,
};

/// Immutable AST traversal trait.
pub trait Visit<'a>: Sized {
    fn visit_mod(&mut self, node: &'a Mod) {
        walk_mod(self, node);
    }

    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        walk_expr(self, expr);
    }

    fn visit_pattern(&mut self, pattern: &'a Pattern) {
        walk_pattern(self, pattern);
    }

    fn visit_type_param(&mut self, param: &'a TypeParam) {
        walk_type_param(self, param);
    }

    fn visit_arguments(&mut self, args: &'a Arguments) {
        walk_arguments(self, args);
    }

    fn visit_arg(&mut self, arg: &'a Arg) {
        walk_arg(self, arg);
    }

    fn visit_keyword(&mut self, kw: &'a Keyword) {
        walk_keyword(self, kw);
    }

    fn visit_comprehension(&mut self, comp: &'a Comprehension) {
        walk_comprehension(self, comp);
    }

    fn visit_except_handler(&mut self, handler: &'a ExceptHandler) {
        walk_except_handler(self, handler);
    }

    fn visit_with_item(&mut self, item: &'a WithItem) {
        walk_with_item(self, item);
    }

    fn visit_match_case(&mut self, case: &'a MatchCase) {
        walk_match_case(self, case);
    }
}

/// Default traversal for [`Mod`].
pub fn walk_mod<'a, V: Visit<'a>>(v: &mut V, node: &'a Mod) {
    match node {
        Mod::Module(m) => {
            for stmt in &m.body {
                v.visit_stmt(stmt);
            }
        }
        Mod::Interactive(m) => {
            for stmt in &m.body {
                v.visit_stmt(stmt);
            }
        }
        Mod::Expression(m) => {
            v.visit_expr(&m.body);
        }
        Mod::FunctionType(m) => {
            for arg in &m.argtypes {
                v.visit_expr(arg);
            }
            v.visit_expr(&m.returns);
        }
    }
}

/// Default traversal for [`Stmt`].
pub fn walk_stmt<'a, V: Visit<'a>>(v: &mut V, stmt: &'a Stmt) {
    match stmt {
        Stmt::FunctionDef(s) => {
            for dec in &s.decorator_list {
                v.visit_expr(dec);
            }
            for tp in &s.type_params {
                v.visit_type_param(tp);
            }
            v.visit_arguments(&s.args);
            if let Some(ret) = &s.returns {
                v.visit_expr(ret);
            }
            for st in &s.body {
                v.visit_stmt(st);
            }
        }
        Stmt::ClassDef(s) => {
            for dec in &s.decorator_list {
                v.visit_expr(dec);
            }
            for tp in &s.type_params {
                v.visit_type_param(tp);
            }
            for base in &s.bases {
                v.visit_expr(base);
            }
            for kw in &s.keywords {
                v.visit_keyword(kw);
            }
            for st in &s.body {
                v.visit_stmt(st);
            }
        }
        Stmt::Return(s) => {
            if let Some(val) = &s.value {
                v.visit_expr(val);
            }
        }
        Stmt::Delete(s) => {
            for target in &s.targets {
                v.visit_expr(target);
            }
        }
        Stmt::Assign(s) => {
            for target in &s.targets {
                v.visit_expr(target);
            }
            v.visit_expr(&s.value);
        }
        Stmt::TypeAlias(s) => {
            v.visit_expr(&s.name);
            for tp in &s.type_params {
                v.visit_type_param(tp);
            }
            v.visit_expr(&s.value);
        }
        Stmt::AugAssign(s) => {
            v.visit_expr(&s.target);
            v.visit_expr(&s.value);
        }
        Stmt::AnnAssign(s) => {
            v.visit_expr(&s.target);
            v.visit_expr(&s.annotation);
            if let Some(val) = &s.value {
                v.visit_expr(val);
            }
        }
        Stmt::For(s) => {
            v.visit_expr(&s.target);
            v.visit_expr(&s.iter);
            for st in &s.body {
                v.visit_stmt(st);
            }
            for st in &s.orelse {
                v.visit_stmt(st);
            }
        }
        Stmt::While(s) => {
            v.visit_expr(&s.test);
            for st in &s.body {
                v.visit_stmt(st);
            }
            for st in &s.orelse {
                v.visit_stmt(st);
            }
        }
        Stmt::If(s) => {
            v.visit_expr(&s.test);
            for st in &s.body {
                v.visit_stmt(st);
            }
            for st in &s.orelse {
                v.visit_stmt(st);
            }
        }
        Stmt::With(s) => {
            for item in &s.items {
                v.visit_with_item(item);
            }
            for st in &s.body {
                v.visit_stmt(st);
            }
        }
        Stmt::Match(s) => {
            v.visit_expr(&s.subject);
            for case in &s.cases {
                v.visit_match_case(case);
            }
        }
        Stmt::Raise(s) => {
            if let Some(exc) = &s.exc {
                v.visit_expr(exc);
            }
            if let Some(cause) = &s.cause {
                v.visit_expr(cause);
            }
        }
        Stmt::Try(s) => {
            for st in &s.body {
                v.visit_stmt(st);
            }
            for handler in &s.handlers {
                v.visit_except_handler(handler);
            }
            for st in &s.orelse {
                v.visit_stmt(st);
            }
            for st in &s.finalbody {
                v.visit_stmt(st);
            }
        }
        Stmt::Assert(s) => {
            v.visit_expr(&s.test);
            if let Some(msg) = &s.msg {
                v.visit_expr(msg);
            }
        }
        Stmt::Expr(s) => {
            v.visit_expr(&s.value);
        }
        Stmt::Import(_)
        | Stmt::ImportFrom(_)
        | Stmt::Global(_)
        | Stmt::Nonlocal(_)
        | Stmt::Pass(_)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Error(_) => {}
    }
}

/// Default traversal for [`Expr`].
pub fn walk_expr<'a, V: Visit<'a>>(v: &mut V, expr: &'a Expr) {
    match expr {
        Expr::BoolOp(e) => {
            for val in &e.values {
                v.visit_expr(val);
            }
        }
        Expr::NamedExpr(e) => {
            v.visit_expr(&e.target);
            v.visit_expr(&e.value);
        }
        Expr::BinOp(e) => {
            v.visit_expr(&e.left);
            v.visit_expr(&e.right);
        }
        Expr::UnaryOp(e) => v.visit_expr(&e.operand),
        Expr::Lambda(e) => {
            v.visit_arguments(&e.args);
            v.visit_expr(&e.body);
        }
        Expr::IfExp(e) => {
            v.visit_expr(&e.test);
            v.visit_expr(&e.body);
            v.visit_expr(&e.orelse);
        }
        Expr::Dict(e) => {
            for k in e.keys.iter().flatten() {
                v.visit_expr(k);
            }
            for val in &e.values {
                v.visit_expr(val);
            }
        }
        Expr::Set(e) => {
            for elt in &e.elts {
                v.visit_expr(elt);
            }
        }
        Expr::ListComp(e) => {
            v.visit_expr(&e.elt);
            for comp in &e.generators {
                v.visit_comprehension(comp);
            }
        }
        Expr::SetComp(e) => {
            v.visit_expr(&e.elt);
            for comp in &e.generators {
                v.visit_comprehension(comp);
            }
        }
        Expr::DictComp(e) => {
            v.visit_expr(&e.key);
            v.visit_expr(&e.value);
            for comp in &e.generators {
                v.visit_comprehension(comp);
            }
        }
        Expr::GeneratorExp(e) => {
            v.visit_expr(&e.elt);
            for comp in &e.generators {
                v.visit_comprehension(comp);
            }
        }
        Expr::Await(e) => v.visit_expr(&e.value),
        Expr::Yield(e) => {
            if let Some(val) = &e.value {
                v.visit_expr(val);
            }
        }
        Expr::YieldFrom(e) => v.visit_expr(&e.value),
        Expr::Compare(e) => {
            v.visit_expr(&e.left);
            for cmp in &e.comparators {
                v.visit_expr(cmp);
            }
        }
        Expr::Call(e) => {
            v.visit_expr(&e.func);
            for arg in &e.args {
                v.visit_expr(arg);
            }
            for kw in &e.keywords {
                v.visit_keyword(kw);
            }
        }
        Expr::FormattedValue(e) => {
            v.visit_expr(&e.value);
            if let Some(spec) = &e.format_spec {
                v.visit_expr(spec);
            }
        }
        Expr::Interpolation(e) => {
            v.visit_expr(&e.value);
            if let Some(spec) = &e.format_spec {
                v.visit_expr(spec);
            }
        }
        Expr::JoinedStr(e) => {
            for val in &e.values {
                v.visit_expr(val);
            }
        }
        Expr::TemplateStr(e) => {
            for val in &e.values {
                v.visit_expr(val);
            }
        }
        Expr::Attribute(e) => v.visit_expr(&e.value),
        Expr::Subscript(e) => {
            v.visit_expr(&e.value);
            v.visit_expr(&e.slice);
        }
        Expr::Starred(e) => v.visit_expr(&e.value),
        Expr::List(e) => {
            for elt in &e.elts {
                v.visit_expr(elt);
            }
        }
        Expr::Tuple(e) => {
            for elt in &e.elts {
                v.visit_expr(elt);
            }
        }
        Expr::Slice(e) => {
            if let Some(l) = &e.lower {
                v.visit_expr(l);
            }
            if let Some(u) = &e.upper {
                v.visit_expr(u);
            }
            if let Some(s) = &e.step {
                v.visit_expr(s);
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
        | Expr::Name(_)
        | Expr::Error(_) => {}
    }
}

/// Default traversal for [`Pattern`].
pub fn walk_pattern<'a, V: Visit<'a>>(v: &mut V, pattern: &'a Pattern) {
    match pattern {
        Pattern::MatchValue(p) => v.visit_expr(&p.value),
        Pattern::MatchSequence(p) => {
            for item in &p.patterns {
                v.visit_pattern(item);
            }
        }
        Pattern::MatchMapping(p) => {
            for k in &p.keys {
                v.visit_expr(k);
            }
            for pat in &p.patterns {
                v.visit_pattern(pat);
            }
        }
        Pattern::MatchClass(p) => {
            v.visit_expr(&p.cls);
            for pat in &p.patterns {
                v.visit_pattern(pat);
            }
            for pat in &p.kwd_patterns {
                v.visit_pattern(pat);
            }
        }
        Pattern::MatchAs(p) => {
            if let Some(inner) = &p.pattern {
                v.visit_pattern(inner);
            }
        }
        Pattern::MatchOr(p) => {
            for pat in &p.patterns {
                v.visit_pattern(pat);
            }
        }
        Pattern::MatchSingleton(_) | Pattern::MatchStar(_) => {}
    }
}

/// Default traversal for [`TypeParam`].
pub fn walk_type_param<'a, V: Visit<'a>>(v: &mut V, param: &'a TypeParam) {
    match param {
        TypeParam::TypeVar(tv) => {
            if let Some(bound) = &tv.bound {
                v.visit_expr(bound);
            }
            if let Some(default) = &tv.default_value {
                v.visit_expr(default);
            }
        }
        TypeParam::ParamSpec(ps) => {
            if let Some(default) = &ps.default_value {
                v.visit_expr(default);
            }
        }
        TypeParam::TypeVarTuple(tvt) => {
            if let Some(default) = &tvt.default_value {
                v.visit_expr(default);
            }
        }
    }
}

/// Default traversal for [`Arguments`].
pub fn walk_arguments<'a, V: Visit<'a>>(v: &mut V, args: &'a Arguments) {
    for arg in &args.posonlyargs {
        v.visit_arg(arg);
    }
    for arg in &args.args {
        v.visit_arg(arg);
    }
    if let Some(vararg) = &args.vararg {
        v.visit_arg(vararg);
    }
    for arg in &args.kwonlyargs {
        v.visit_arg(arg);
    }
    for def in args.kw_defaults.iter().flatten() {
        v.visit_expr(def);
    }
    if let Some(kwarg) = &args.kwarg {
        v.visit_arg(kwarg);
    }
    for def in &args.defaults {
        v.visit_expr(def);
    }
}

/// Default traversal for [`Arg`].
pub fn walk_arg<'a, V: Visit<'a>>(v: &mut V, arg: &'a Arg) {
    if let Some(ann) = &arg.annotation {
        v.visit_expr(ann);
    }
}

/// Default traversal for [`Keyword`].
pub fn walk_keyword<'a, V: Visit<'a>>(v: &mut V, kw: &'a Keyword) {
    v.visit_expr(&kw.value);
}

/// Default traversal for [`Comprehension`].
pub fn walk_comprehension<'a, V: Visit<'a>>(v: &mut V, comp: &'a Comprehension) {
    v.visit_expr(&comp.target);
    v.visit_expr(&comp.iter);
    for cond in &comp.ifs {
        v.visit_expr(cond);
    }
}

/// Default traversal for [`ExceptHandler`].
pub fn walk_except_handler<'a, V: Visit<'a>>(v: &mut V, handler: &'a ExceptHandler) {
    if let Some(ty) = &handler.type_ {
        v.visit_expr(ty);
    }
    for stmt in &handler.body {
        v.visit_stmt(stmt);
    }
}

/// Default traversal for [`WithItem`].
pub fn walk_with_item<'a, V: Visit<'a>>(v: &mut V, item: &'a WithItem) {
    v.visit_expr(&item.context_expr);
    if let Some(vars) = &item.optional_vars {
        v.visit_expr(vars);
    }
}

/// Default traversal for [`MatchCase`].
pub fn walk_match_case<'a, V: Visit<'a>>(v: &mut V, case: &'a MatchCase) {
    v.visit_pattern(&case.pattern);
    if let Some(guard) = &case.guard {
        v.visit_expr(guard);
    }
    for stmt in &case.body {
        v.visit_stmt(stmt);
    }
}

/// Mutable AST traversal trait.
pub trait VisitMut: Sized {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        walk_expr_mut(self, expr);
    }
}

/// Default mutable traversal for [`Stmt`].
pub fn walk_stmt_mut<V: VisitMut>(v: &mut V, stmt: &mut Stmt) {
    match stmt {
        Stmt::FunctionDef(s) => {
            for dec in &mut s.decorator_list {
                v.visit_expr_mut(dec);
            }
            if let Some(ret) = &mut s.returns {
                v.visit_expr_mut(ret);
            }
            for st in &mut s.body {
                v.visit_stmt_mut(st);
            }
        }
        Stmt::ClassDef(s) => {
            for dec in &mut s.decorator_list {
                v.visit_expr_mut(dec);
            }
            for base in &mut s.bases {
                v.visit_expr_mut(base);
            }
            for kw in &mut s.keywords {
                v.visit_expr_mut(&mut kw.value);
            }
            for st in &mut s.body {
                v.visit_stmt_mut(st);
            }
        }
        Stmt::Return(s) => {
            if let Some(val) = &mut s.value {
                v.visit_expr_mut(val);
            }
        }
        Stmt::Delete(s) => {
            for target in &mut s.targets {
                v.visit_expr_mut(target);
            }
        }
        Stmt::Assign(s) => {
            for target in &mut s.targets {
                v.visit_expr_mut(target);
            }
            v.visit_expr_mut(&mut s.value);
        }
        Stmt::TypeAlias(s) => {
            v.visit_expr_mut(&mut s.name);
            v.visit_expr_mut(&mut s.value);
        }
        Stmt::AugAssign(s) => {
            v.visit_expr_mut(&mut s.target);
            v.visit_expr_mut(&mut s.value);
        }
        Stmt::AnnAssign(s) => {
            v.visit_expr_mut(&mut s.target);
            v.visit_expr_mut(&mut s.annotation);
            if let Some(val) = &mut s.value {
                v.visit_expr_mut(val);
            }
        }
        Stmt::For(s) => {
            v.visit_expr_mut(&mut s.target);
            v.visit_expr_mut(&mut s.iter);
            for st in &mut s.body {
                v.visit_stmt_mut(st);
            }
            for st in &mut s.orelse {
                v.visit_stmt_mut(st);
            }
        }
        Stmt::While(s) => {
            v.visit_expr_mut(&mut s.test);
            for st in &mut s.body {
                v.visit_stmt_mut(st);
            }
            for st in &mut s.orelse {
                v.visit_stmt_mut(st);
            }
        }
        Stmt::If(s) => {
            v.visit_expr_mut(&mut s.test);
            for st in &mut s.body {
                v.visit_stmt_mut(st);
            }
            for st in &mut s.orelse {
                v.visit_stmt_mut(st);
            }
        }
        Stmt::With(s) => {
            for item in &mut s.items {
                v.visit_expr_mut(&mut item.context_expr);
                if let Some(vars) = &mut item.optional_vars {
                    v.visit_expr_mut(vars);
                }
            }
            for st in &mut s.body {
                v.visit_stmt_mut(st);
            }
        }
        Stmt::Match(s) => {
            v.visit_expr_mut(&mut s.subject);
            for case in &mut s.cases {
                if let Some(guard) = &mut case.guard {
                    v.visit_expr_mut(guard);
                }
                for st in &mut case.body {
                    v.visit_stmt_mut(st);
                }
            }
        }
        Stmt::Raise(s) => {
            if let Some(exc) = &mut s.exc {
                v.visit_expr_mut(exc);
            }
            if let Some(cause) = &mut s.cause {
                v.visit_expr_mut(cause);
            }
        }
        Stmt::Try(s) => {
            for st in &mut s.body {
                v.visit_stmt_mut(st);
            }
            for handler in &mut s.handlers {
                if let Some(ty) = &mut handler.type_ {
                    v.visit_expr_mut(ty);
                }
                for st in &mut handler.body {
                    v.visit_stmt_mut(st);
                }
            }
            for st in &mut s.orelse {
                v.visit_stmt_mut(st);
            }
            for st in &mut s.finalbody {
                v.visit_stmt_mut(st);
            }
        }
        Stmt::Assert(s) => {
            v.visit_expr_mut(&mut s.test);
            if let Some(msg) = &mut s.msg {
                v.visit_expr_mut(msg);
            }
        }
        Stmt::Expr(s) => v.visit_expr_mut(&mut s.value),
        Stmt::Import(_)
        | Stmt::ImportFrom(_)
        | Stmt::Global(_)
        | Stmt::Nonlocal(_)
        | Stmt::Pass(_)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Error(_) => {}
    }
}

/// Default mutable traversal for [`Expr`].
pub fn walk_expr_mut<V: VisitMut>(v: &mut V, expr: &mut Expr) {
    match expr {
        Expr::BoolOp(e) => {
            for val in &mut e.values {
                v.visit_expr_mut(val);
            }
        }
        Expr::NamedExpr(e) => {
            v.visit_expr_mut(&mut e.target);
            v.visit_expr_mut(&mut e.value);
        }
        Expr::BinOp(e) => {
            v.visit_expr_mut(&mut e.left);
            v.visit_expr_mut(&mut e.right);
        }
        Expr::UnaryOp(e) => v.visit_expr_mut(&mut e.operand),
        Expr::Lambda(e) => v.visit_expr_mut(&mut e.body),
        Expr::IfExp(e) => {
            v.visit_expr_mut(&mut e.test);
            v.visit_expr_mut(&mut e.body);
            v.visit_expr_mut(&mut e.orelse);
        }
        Expr::Dict(e) => {
            for k in e.keys.iter_mut().flatten() {
                v.visit_expr_mut(k);
            }
            for val in &mut e.values {
                v.visit_expr_mut(val);
            }
        }
        Expr::Set(e) => {
            for elt in &mut e.elts {
                v.visit_expr_mut(elt);
            }
        }
        Expr::ListComp(e) => {
            v.visit_expr_mut(&mut e.elt);
            for comp in &mut e.generators {
                v.visit_expr_mut(&mut comp.target);
                v.visit_expr_mut(&mut comp.iter);
                for cond in &mut comp.ifs {
                    v.visit_expr_mut(cond);
                }
            }
        }
        Expr::SetComp(e) => {
            v.visit_expr_mut(&mut e.elt);
            for comp in &mut e.generators {
                v.visit_expr_mut(&mut comp.target);
                v.visit_expr_mut(&mut comp.iter);
                for cond in &mut comp.ifs {
                    v.visit_expr_mut(cond);
                }
            }
        }
        Expr::DictComp(e) => {
            v.visit_expr_mut(&mut e.key);
            v.visit_expr_mut(&mut e.value);
            for comp in &mut e.generators {
                v.visit_expr_mut(&mut comp.target);
                v.visit_expr_mut(&mut comp.iter);
                for cond in &mut comp.ifs {
                    v.visit_expr_mut(cond);
                }
            }
        }
        Expr::GeneratorExp(e) => {
            v.visit_expr_mut(&mut e.elt);
            for comp in &mut e.generators {
                v.visit_expr_mut(&mut comp.target);
                v.visit_expr_mut(&mut comp.iter);
                for cond in &mut comp.ifs {
                    v.visit_expr_mut(cond);
                }
            }
        }
        Expr::Await(e) => v.visit_expr_mut(&mut e.value),
        Expr::Yield(e) => {
            if let Some(val) = &mut e.value {
                v.visit_expr_mut(val);
            }
        }
        Expr::YieldFrom(e) => v.visit_expr_mut(&mut e.value),
        Expr::Compare(e) => {
            v.visit_expr_mut(&mut e.left);
            for cmp in &mut e.comparators {
                v.visit_expr_mut(cmp);
            }
        }
        Expr::Call(e) => {
            v.visit_expr_mut(&mut e.func);
            for arg in &mut e.args {
                v.visit_expr_mut(arg);
            }
            for kw in &mut e.keywords {
                v.visit_expr_mut(&mut kw.value);
            }
        }
        Expr::FormattedValue(e) => {
            v.visit_expr_mut(&mut e.value);
            if let Some(spec) = &mut e.format_spec {
                v.visit_expr_mut(spec);
            }
        }
        Expr::Interpolation(e) => {
            v.visit_expr_mut(&mut e.value);
            if let Some(spec) = &mut e.format_spec {
                v.visit_expr_mut(spec);
            }
        }
        Expr::JoinedStr(e) => {
            for val in &mut e.values {
                v.visit_expr_mut(val);
            }
        }
        Expr::TemplateStr(e) => {
            for val in &mut e.values {
                v.visit_expr_mut(val);
            }
        }
        Expr::Attribute(e) => v.visit_expr_mut(&mut e.value),
        Expr::Subscript(e) => {
            v.visit_expr_mut(&mut e.value);
            v.visit_expr_mut(&mut e.slice);
        }
        Expr::Starred(e) => v.visit_expr_mut(&mut e.value),
        Expr::List(e) => {
            for elt in &mut e.elts {
                v.visit_expr_mut(elt);
            }
        }
        Expr::Tuple(e) => {
            for elt in &mut e.elts {
                v.visit_expr_mut(elt);
            }
        }
        Expr::Slice(e) => {
            if let Some(l) = &mut e.lower {
                v.visit_expr_mut(l);
            }
            if let Some(u) = &mut e.upper {
                v.visit_expr_mut(u);
            }
            if let Some(s) = &mut e.step {
                v.visit_expr_mut(s);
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
        | Expr::Name(_)
        | Expr::Error(_) => {}
    }
}
