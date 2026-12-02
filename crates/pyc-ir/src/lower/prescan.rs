//! AST pre-scans for introspection flags, single-assignment tracking, pointer mutations,
//! yield detection, and operator/type-hint mapping helpers.

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ast::{CmpOp, Expr, IntValue, Operator, Stmt, UnaryOp};
use pyc_source::{Interner, SymbolId};

use crate::ir::{BinOpKind, CmpKind, IrType, UnaryOpKind};

#[derive(Copy, Clone, Default, Debug)]
pub(super) struct IntrospectionFlags {
    pub(super) uses_tracing: bool,
    pub(super) uses_frame_introspection: bool,
    pub(super) needs_frame_locals: bool,
    pub(super) imports_inspect: bool,
}

pub(super) fn scan_stmts_introspection(stmts: &[Stmt], interner: &Interner) -> IntrospectionFlags {
    let mut flags = IntrospectionFlags::default();
    for s in stmts {
        scan_stmt_introspection(s, interner, &mut flags);
    }
    flags
}

fn scan_stmt_introspection(stmt: &Stmt, interner: &Interner, flags: &mut IntrospectionFlags) {
    match stmt {
        Stmt::Import(imp) => {
            for al in &imp.names {
                let n = interner.resolve(al.name);
                if n == "inspect" {
                    flags.imports_inspect = true;
                }
                if n == "sys.monitoring" {
                    flags.uses_tracing = true;
                }
            }
        }
        Stmt::ImportFrom(imp) => {
            if let Some(m) = imp.module {
                let mn = interner.resolve(m);
                if mn == "inspect" {
                    flags.imports_inspect = true;
                    for al in &imp.names {
                        if matches!(
                            interner.resolve(al.name),
                            "currentframe" | "stack" | "trace"
                        ) {
                            flags.uses_frame_introspection = true;
                            flags.needs_frame_locals = true;
                        }
                    }
                } else if mn == "sys" {
                    for al in &imp.names {
                        match interner.resolve(al.name) {
                            "settrace" | "setprofile" | "monitoring" => {
                                flags.uses_tracing = true;
                                flags.needs_frame_locals = true;
                            }
                            "_getframe" => {
                                flags.uses_frame_introspection = true;
                                flags.needs_frame_locals = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Stmt::FunctionDef(f) => {
            for d in &f.decorator_list {
                scan_expr_introspection(d, interner, flags);
            }
            for s in &f.body {
                scan_stmt_introspection(s, interner, flags);
            }
        }
        Stmt::ClassDef(c) => {
            for d in &c.decorator_list {
                scan_expr_introspection(d, interner, flags);
            }
            for s in &c.body {
                scan_stmt_introspection(s, interner, flags);
            }
        }
        Stmt::Return(r) => {
            if let Some(v) = &r.value {
                scan_expr_introspection(v, interner, flags);
            }
        }
        Stmt::Assign(a) => scan_expr_introspection(&a.value, interner, flags),
        Stmt::AnnAssign(a) => {
            if let Some(v) = &a.value {
                scan_expr_introspection(v, interner, flags);
            }
        }
        Stmt::AugAssign(a) => scan_expr_introspection(&a.value, interner, flags),
        Stmt::Expr(e) => scan_expr_introspection(&e.value, interner, flags),
        Stmt::Raise(r) => {
            if let Some(e) = &r.exc {
                scan_expr_introspection(e, interner, flags);
            }
            if let Some(c) = &r.cause {
                scan_expr_introspection(c, interner, flags);
            }
        }
        Stmt::Assert(a) => {
            scan_expr_introspection(&a.test, interner, flags);
            if let Some(m) = &a.msg {
                scan_expr_introspection(m, interner, flags);
            }
        }
        Stmt::If(i) => {
            scan_expr_introspection(&i.test, interner, flags);
            for s in &i.body {
                scan_stmt_introspection(s, interner, flags);
            }
            for s in &i.orelse {
                scan_stmt_introspection(s, interner, flags);
            }
        }
        Stmt::While(w) => {
            scan_expr_introspection(&w.test, interner, flags);
            for s in &w.body {
                scan_stmt_introspection(s, interner, flags);
            }
            for s in &w.orelse {
                scan_stmt_introspection(s, interner, flags);
            }
        }
        Stmt::For(f) => {
            scan_expr_introspection(&f.iter, interner, flags);
            for s in &f.body {
                scan_stmt_introspection(s, interner, flags);
            }
            for s in &f.orelse {
                scan_stmt_introspection(s, interner, flags);
            }
        }
        Stmt::With(w) => {
            for item in &w.items {
                scan_expr_introspection(&item.context_expr, interner, flags);
            }
            for s in &w.body {
                scan_stmt_introspection(s, interner, flags);
            }
        }
        Stmt::Try(t) => {
            for s in &t.body {
                scan_stmt_introspection(s, interner, flags);
            }
            for h in &t.handlers {
                for s in &h.body {
                    scan_stmt_introspection(s, interner, flags);
                }
            }
            for s in &t.orelse {
                scan_stmt_introspection(s, interner, flags);
            }
            for s in &t.finalbody {
                scan_stmt_introspection(s, interner, flags);
            }
        }
        Stmt::Match(m) => {
            scan_expr_introspection(&m.subject, interner, flags);
            for c in &m.cases {
                if let Some(g) = &c.guard {
                    scan_expr_introspection(g, interner, flags);
                }
                for s in &c.body {
                    scan_stmt_introspection(s, interner, flags);
                }
            }
        }
        _ => {}
    }
}

fn scan_expr_introspection(expr: &Expr, interner: &Interner, flags: &mut IntrospectionFlags) {
    match expr {
        Expr::Name(n) => match interner.resolve(n.id) {
            "settrace" | "setprofile" | "monitoring" => {
                flags.uses_tracing = true;
                flags.needs_frame_locals = true;
            }
            "_getframe" | "currentframe" => {
                flags.uses_frame_introspection = true;
                flags.needs_frame_locals = true;
            }
            "locals" | "eval" | "exec" => {
                flags.needs_frame_locals = true;
            }
            _ => {}
        },
        Expr::Attribute(a) => {
            let attr = interner.resolve(a.attr);
            match attr {
                "settrace" | "setprofile" | "monitoring" => {
                    flags.uses_tracing = true;
                    flags.needs_frame_locals = true;
                }
                "_getframe" | "currentframe" => {
                    flags.uses_frame_introspection = true;
                    flags.needs_frame_locals = true;
                }
                "stack" | "trace"
                    if flags.imports_inspect
                        || matches!(&*a.value, Expr::Name(n) if interner.resolve(n.id) == "inspect") =>
                {
                    flags.uses_frame_introspection = true;
                    flags.needs_frame_locals = true;
                }
                _ => {}
            }
            scan_expr_introspection(&a.value, interner, flags);
        }
        Expr::Call(c) => {
            if let Expr::Name(n) = &*c.func
                && interner.resolve(n.id) == "vars"
                && c.args.is_empty()
            {
                flags.needs_frame_locals = true;
            }
            scan_expr_introspection(&c.func, interner, flags);
            for a in &c.args {
                scan_expr_introspection(a, interner, flags);
            }
            for k in &c.keywords {
                scan_expr_introspection(&k.value, interner, flags);
            }
        }
        Expr::BinOp(e) => {
            scan_expr_introspection(&e.left, interner, flags);
            scan_expr_introspection(&e.right, interner, flags);
        }
        Expr::UnaryOp(e) => scan_expr_introspection(&e.operand, interner, flags),
        Expr::BoolOp(e) => {
            for v in &e.values {
                scan_expr_introspection(v, interner, flags);
            }
        }
        Expr::Compare(e) => {
            scan_expr_introspection(&e.left, interner, flags);
            for c in &e.comparators {
                scan_expr_introspection(c, interner, flags);
            }
        }
        Expr::IfExp(e) => {
            scan_expr_introspection(&e.test, interner, flags);
            scan_expr_introspection(&e.body, interner, flags);
            scan_expr_introspection(&e.orelse, interner, flags);
        }
        Expr::Lambda(e) => scan_expr_introspection(&e.body, interner, flags),
        Expr::NamedExpr(e) => scan_expr_introspection(&e.value, interner, flags),
        Expr::List(e) => {
            for x in &e.elts {
                scan_expr_introspection(x, interner, flags);
            }
        }
        Expr::Tuple(e) => {
            for x in &e.elts {
                scan_expr_introspection(x, interner, flags);
            }
        }
        Expr::Set(e) => {
            for x in &e.elts {
                scan_expr_introspection(x, interner, flags);
            }
        }
        Expr::Dict(e) => {
            for k in e.keys.iter().flatten() {
                scan_expr_introspection(k, interner, flags);
            }
            for v in &e.values {
                scan_expr_introspection(v, interner, flags);
            }
        }
        Expr::ListComp(e) => {
            scan_expr_introspection(&e.elt, interner, flags);
            for g in &e.generators {
                scan_expr_introspection(&g.iter, interner, flags);
                for i in &g.ifs {
                    scan_expr_introspection(i, interner, flags);
                }
            }
        }
        Expr::SetComp(e) => {
            scan_expr_introspection(&e.elt, interner, flags);
            for g in &e.generators {
                scan_expr_introspection(&g.iter, interner, flags);
                for i in &g.ifs {
                    scan_expr_introspection(i, interner, flags);
                }
            }
        }
        Expr::GeneratorExp(e) => {
            scan_expr_introspection(&e.elt, interner, flags);
            for g in &e.generators {
                scan_expr_introspection(&g.iter, interner, flags);
                for i in &g.ifs {
                    scan_expr_introspection(i, interner, flags);
                }
            }
        }
        Expr::DictComp(e) => {
            scan_expr_introspection(&e.key, interner, flags);
            scan_expr_introspection(&e.value, interner, flags);
            for g in &e.generators {
                scan_expr_introspection(&g.iter, interner, flags);
                for i in &g.ifs {
                    scan_expr_introspection(i, interner, flags);
                }
            }
        }
        Expr::Subscript(e) => {
            scan_expr_introspection(&e.value, interner, flags);
            scan_expr_introspection(&e.slice, interner, flags);
        }
        Expr::Slice(e) => {
            if let Some(x) = &e.lower {
                scan_expr_introspection(x, interner, flags);
            }
            if let Some(x) = &e.upper {
                scan_expr_introspection(x, interner, flags);
            }
            if let Some(x) = &e.step {
                scan_expr_introspection(x, interner, flags);
            }
        }
        Expr::Await(e) => scan_expr_introspection(&e.value, interner, flags),
        Expr::Yield(e) => {
            if let Some(v) = &e.value {
                scan_expr_introspection(v, interner, flags);
            }
        }
        Expr::YieldFrom(e) => scan_expr_introspection(&e.value, interner, flags),
        Expr::JoinedStr(e) => {
            for v in &e.values {
                scan_expr_introspection(v, interner, flags);
            }
        }
        Expr::FormattedValue(e) => {
            scan_expr_introspection(&e.value, interner, flags);
            if let Some(s) = &e.format_spec {
                scan_expr_introspection(s, interner, flags);
            }
        }
        Expr::Starred(e) => scan_expr_introspection(&e.value, interner, flags),
        _ => {}
    }
}

pub(crate) fn collect_stmt_top_assigns(stmt: &Stmt, counts: &mut FxHashMap<SymbolId, u32>) {
    match stmt {
        Stmt::FunctionDef(f) => {
            *counts.entry(f.name).or_insert(0) += 1;
        }
        Stmt::ClassDef(c) => {
            *counts.entry(c.name).or_insert(0) += 1;
        }
        Stmt::Assign(a) => {
            for t in &a.targets {
                collect_target_names(t, counts);
            }
        }
        Stmt::AnnAssign(a) => {
            if a.value.is_some() {
                collect_target_names(&a.target, counts);
            }
        }
        Stmt::AugAssign(a) => collect_target_names(&a.target, counts),
        Stmt::Delete(d) => {
            for t in &d.targets {
                collect_target_names(t, counts);
            }
        }
        Stmt::Import(imp) => {
            for al in &imp.names {
                *counts.entry(al.asname.unwrap_or(al.name)).or_insert(0) += 1;
            }
        }
        Stmt::ImportFrom(imp) => {
            for al in &imp.names {
                *counts.entry(al.asname.unwrap_or(al.name)).or_insert(0) += 1;
            }
        }
        Stmt::For(f) => {
            collect_target_names(&f.target, counts);
            for s in &f.body {
                collect_stmt_top_assigns(s, counts);
            }
            for s in &f.orelse {
                collect_stmt_top_assigns(s, counts);
            }
        }
        Stmt::While(w) => {
            for s in &w.body {
                collect_stmt_top_assigns(s, counts);
            }
            for s in &w.orelse {
                collect_stmt_top_assigns(s, counts);
            }
        }
        Stmt::If(i) => {
            for s in &i.body {
                collect_stmt_top_assigns(s, counts);
            }
            for s in &i.orelse {
                collect_stmt_top_assigns(s, counts);
            }
        }
        Stmt::With(w) => {
            for item in &w.items {
                if let Some(v) = &item.optional_vars {
                    collect_target_names(v, counts);
                }
            }
            for s in &w.body {
                collect_stmt_top_assigns(s, counts);
            }
        }
        Stmt::Try(t) => {
            for s in &t.body {
                collect_stmt_top_assigns(s, counts);
            }
            for h in &t.handlers {
                if let Some(name) = h.name {
                    *counts.entry(name).or_insert(0) += 1;
                }
                for s in &h.body {
                    collect_stmt_top_assigns(s, counts);
                }
            }
            for s in &t.orelse {
                collect_stmt_top_assigns(s, counts);
            }
            for s in &t.finalbody {
                collect_stmt_top_assigns(s, counts);
            }
        }
        Stmt::Match(m) => {
            for c in &m.cases {
                for s in &c.body {
                    collect_stmt_top_assigns(s, counts);
                }
            }
        }
        _ => {}
    }
}

fn collect_target_names(expr: &Expr, counts: &mut FxHashMap<SymbolId, u32>) {
    match expr {
        Expr::Name(n) => {
            *counts.entry(n.id).or_insert(0) += 1;
        }
        Expr::Tuple(t) => {
            for e in &t.elts {
                collect_target_names(e, counts);
            }
        }
        Expr::List(l) => {
            for e in &l.elts {
                collect_target_names(e, counts);
            }
        }
        Expr::Starred(s) => collect_target_names(&s.value, counts),
        _ => {}
    }
}

/// Conservatively records any local symbol whose `._ptr` might change (via `.close()`,
/// `._ptr = ...`, `del x`, or escaping as a call/container argument).
pub(super) fn scan_stmt_ptr_mutations(
    stmt: &Stmt,
    interner: &Interner,
    out: &mut FxHashSet<SymbolId>,
) {
    match stmt {
        Stmt::FunctionDef(_) | Stmt::ClassDef(_) | Stmt::TypeAlias(_) => {}
        Stmt::Delete(d) => {
            for t in &d.targets {
                if let Expr::Name(n) = t {
                    out.insert(n.id);
                } else if let Expr::Attribute(a) = t
                    && let Expr::Name(n) = &*a.value
                {
                    out.insert(n.id);
                }
            }
        }
        Stmt::Assign(a) => {
            for t in &a.targets {
                if let Expr::Attribute(at) = t
                    && let Expr::Name(n) = &*at.value
                    && interner.resolve(at.attr) == "_ptr"
                {
                    out.insert(n.id);
                }
            }
            scan_expr_ptr_mutations(&a.value, interner, out);
        }
        Stmt::AnnAssign(a) => {
            if let Expr::Attribute(at) = &*a.target
                && let Expr::Name(n) = &*at.value
                && interner.resolve(at.attr) == "_ptr"
            {
                out.insert(n.id);
            }
            if let Some(v) = &a.value {
                scan_expr_ptr_mutations(v, interner, out);
            }
        }
        Stmt::AugAssign(a) => scan_expr_ptr_mutations(&a.value, interner, out),
        Stmt::Return(r) => {
            if let Some(v) = &r.value {
                scan_expr_ptr_mutations(v, interner, out);
            }
        }
        Stmt::Expr(e) => scan_expr_ptr_mutations(&e.value, interner, out),
        Stmt::If(i) => {
            scan_expr_ptr_mutations(&i.test, interner, out);
            for s in &i.body {
                scan_stmt_ptr_mutations(s, interner, out);
            }
            for s in &i.orelse {
                scan_stmt_ptr_mutations(s, interner, out);
            }
        }
        Stmt::While(w) => {
            scan_expr_ptr_mutations(&w.test, interner, out);
            for s in &w.body {
                scan_stmt_ptr_mutations(s, interner, out);
            }
            for s in &w.orelse {
                scan_stmt_ptr_mutations(s, interner, out);
            }
        }
        Stmt::For(f) => {
            scan_expr_ptr_mutations(&f.iter, interner, out);
            for s in &f.body {
                scan_stmt_ptr_mutations(s, interner, out);
            }
            for s in &f.orelse {
                scan_stmt_ptr_mutations(s, interner, out);
            }
        }
        Stmt::With(w) => {
            for it in &w.items {
                if let Expr::Name(n) = &it.context_expr {
                    out.insert(n.id);
                }
                scan_expr_ptr_mutations(&it.context_expr, interner, out);
            }
            for s in &w.body {
                scan_stmt_ptr_mutations(s, interner, out);
            }
        }
        Stmt::Try(t) => {
            for s in &t.body {
                scan_stmt_ptr_mutations(s, interner, out);
            }
            for h in &t.handlers {
                for s in &h.body {
                    scan_stmt_ptr_mutations(s, interner, out);
                }
            }
            for s in &t.orelse {
                scan_stmt_ptr_mutations(s, interner, out);
            }
            for s in &t.finalbody {
                scan_stmt_ptr_mutations(s, interner, out);
            }
        }
        Stmt::Match(m) => {
            scan_expr_ptr_mutations(&m.subject, interner, out);
            for c in &m.cases {
                for s in &c.body {
                    scan_stmt_ptr_mutations(s, interner, out);
                }
            }
        }
        _ => {}
    }
}

fn scan_expr_ptr_mutations(expr: &Expr, interner: &Interner, out: &mut FxHashSet<SymbolId>) {
    match expr {
        Expr::Call(c) => {
            if let Expr::Attribute(at) = &*c.func
                && let Expr::Name(n) = &*at.value
                && matches!(interner.resolve(at.attr), "close" | "__exit__" | "__del__")
            {
                out.insert(n.id);
            }
            scan_expr_ptr_mutations(&c.func, interner, out);
            for a in &c.args {
                if let Expr::Name(n) = a {
                    out.insert(n.id);
                }
                scan_expr_ptr_mutations(a, interner, out);
            }
            for k in &c.keywords {
                if let Expr::Name(n) = &k.value {
                    out.insert(n.id);
                }
                scan_expr_ptr_mutations(&k.value, interner, out);
            }
        }
        Expr::BinOp(b) => {
            scan_expr_ptr_mutations(&b.left, interner, out);
            scan_expr_ptr_mutations(&b.right, interner, out);
        }
        Expr::UnaryOp(u) => scan_expr_ptr_mutations(&u.operand, interner, out),
        Expr::BoolOp(b) => {
            for v in &b.values {
                scan_expr_ptr_mutations(v, interner, out);
            }
        }
        Expr::Compare(c) => {
            scan_expr_ptr_mutations(&c.left, interner, out);
            for v in &c.comparators {
                scan_expr_ptr_mutations(v, interner, out);
            }
        }
        Expr::IfExp(i) => {
            scan_expr_ptr_mutations(&i.test, interner, out);
            scan_expr_ptr_mutations(&i.body, interner, out);
            scan_expr_ptr_mutations(&i.orelse, interner, out);
        }
        Expr::Attribute(a) => scan_expr_ptr_mutations(&a.value, interner, out),
        Expr::Subscript(s) => {
            scan_expr_ptr_mutations(&s.value, interner, out);
            scan_expr_ptr_mutations(&s.slice, interner, out);
        }
        Expr::List(l) => {
            for e in &l.elts {
                scan_expr_ptr_mutations(e, interner, out);
            }
        }
        Expr::Tuple(t) => {
            for e in &t.elts {
                scan_expr_ptr_mutations(e, interner, out);
            }
        }
        Expr::JoinedStr(j) => {
            for e in &j.values {
                scan_expr_ptr_mutations(e, interner, out);
            }
        }
        Expr::FormattedValue(f) => scan_expr_ptr_mutations(&f.value, interner, out),
        Expr::NamedExpr(n) => scan_expr_ptr_mutations(&n.value, interner, out),
        _ => {}
    }
}

pub(super) fn stmt_slice_contains_yield(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_contains_yield)
}

fn stmt_contains_yield(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::FunctionDef(_) | Stmt::ClassDef(_) | Stmt::TypeAlias(_) => false,
        Stmt::Return(r) => r.value.as_deref().is_some_and(expr_contains_yield),
        Stmt::Assign(a) => expr_contains_yield(&a.value),
        Stmt::AnnAssign(a) => a.value.as_deref().is_some_and(expr_contains_yield),
        Stmt::AugAssign(a) => expr_contains_yield(&a.value),
        Stmt::Expr(e) => expr_contains_yield(&e.value),
        Stmt::Raise(r) => {
            r.exc.as_deref().is_some_and(expr_contains_yield)
                || r.cause.as_deref().is_some_and(expr_contains_yield)
        }
        Stmt::Assert(a) => {
            expr_contains_yield(&a.test) || a.msg.as_deref().is_some_and(expr_contains_yield)
        }
        Stmt::If(i) => {
            expr_contains_yield(&i.test)
                || stmt_slice_contains_yield(&i.body)
                || stmt_slice_contains_yield(&i.orelse)
        }
        Stmt::While(w) => {
            expr_contains_yield(&w.test)
                || stmt_slice_contains_yield(&w.body)
                || stmt_slice_contains_yield(&w.orelse)
        }
        Stmt::For(f) => {
            expr_contains_yield(&f.iter)
                || stmt_slice_contains_yield(&f.body)
                || stmt_slice_contains_yield(&f.orelse)
        }
        Stmt::With(w) => {
            w.items
                .iter()
                .any(|it| expr_contains_yield(&it.context_expr))
                || stmt_slice_contains_yield(&w.body)
        }
        Stmt::Try(t) => {
            stmt_slice_contains_yield(&t.body)
                || t.handlers
                    .iter()
                    .any(|h| stmt_slice_contains_yield(&h.body))
                || stmt_slice_contains_yield(&t.orelse)
                || stmt_slice_contains_yield(&t.finalbody)
        }
        Stmt::Match(m) => {
            expr_contains_yield(&m.subject)
                || m.cases.iter().any(|c| stmt_slice_contains_yield(&c.body))
        }
        _ => false,
    }
}

fn expr_contains_yield(expr: &Expr) -> bool {
    match expr {
        Expr::Yield(_) | Expr::YieldFrom(_) => true,
        Expr::Lambda(_) => false,
        Expr::Await(e) => expr_contains_yield(&e.value),
        Expr::BoolOp(e) => e.values.iter().any(expr_contains_yield),
        Expr::NamedExpr(e) => expr_contains_yield(&e.value),
        Expr::BinOp(e) => expr_contains_yield(&e.left) || expr_contains_yield(&e.right),
        Expr::UnaryOp(e) => expr_contains_yield(&e.operand),
        Expr::IfExp(e) => {
            expr_contains_yield(&e.test)
                || expr_contains_yield(&e.body)
                || expr_contains_yield(&e.orelse)
        }
        Expr::Compare(e) => {
            expr_contains_yield(&e.left) || e.comparators.iter().any(expr_contains_yield)
        }
        Expr::Call(e) => {
            expr_contains_yield(&e.func)
                || e.args.iter().any(expr_contains_yield)
                || e.keywords.iter().any(|k| expr_contains_yield(&k.value))
        }
        Expr::List(e) => e.elts.iter().any(expr_contains_yield),
        Expr::Tuple(e) => e.elts.iter().any(expr_contains_yield),
        Expr::Set(e) => e.elts.iter().any(expr_contains_yield),
        Expr::Dict(e) => {
            e.keys.iter().flatten().any(expr_contains_yield)
                || e.values.iter().any(expr_contains_yield)
        }
        Expr::Attribute(e) => expr_contains_yield(&e.value),
        Expr::Subscript(e) => expr_contains_yield(&e.value) || expr_contains_yield(&e.slice),
        Expr::Slice(e) => {
            e.lower.as_deref().is_some_and(expr_contains_yield)
                || e.upper.as_deref().is_some_and(expr_contains_yield)
                || e.step.as_deref().is_some_and(expr_contains_yield)
        }
        Expr::JoinedStr(e) => e.values.iter().any(expr_contains_yield),
        Expr::FormattedValue(e) => {
            expr_contains_yield(&e.value)
                || e.format_spec.as_deref().is_some_and(expr_contains_yield)
        }
        Expr::Starred(e) => expr_contains_yield(&e.value),
        _ => false,
    }
}

pub(super) fn parse_type_hint(expr: &Expr, interner: &Interner) -> Option<IrType> {
    if let Expr::Name(n) = expr {
        match interner.resolve(n.id) {
            "int" => Some(IrType::Int64),
            "float" => Some(IrType::Float64),
            "bool" => Some(IrType::Bool),
            _ => None,
        }
    } else {
        None
    }
}

pub(super) fn eval_const_i64(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::IntLiteral(i) => match &i.value {
            IntValue::Small(n) => i64::try_from(*n).ok(),
            IntValue::Big(_) => None,
        },
        Expr::UnaryOp(u) if u.op == UnaryOp::USub => eval_const_i64(&u.operand)?.checked_neg(),
        Expr::UnaryOp(u) if u.op == UnaryOp::UAdd => eval_const_i64(&u.operand),
        _ => None,
    }
}

pub(super) fn map_binop(op: Operator) -> BinOpKind {
    match op {
        Operator::Add => BinOpKind::Add,
        Operator::Sub => BinOpKind::Sub,
        Operator::Mult => BinOpKind::Mul,
        Operator::Div => BinOpKind::Div,
        Operator::FloorDiv => BinOpKind::FloorDiv,
        Operator::Mod => BinOpKind::Mod,
        Operator::Pow => BinOpKind::Pow,
        Operator::MatMult => BinOpKind::MatMult,
        Operator::BitAnd => BinOpKind::BitAnd,
        Operator::BitOr => BinOpKind::BitOr,
        Operator::BitXor => BinOpKind::BitXor,
        Operator::LShift => BinOpKind::LShift,
        Operator::RShift => BinOpKind::RShift,
    }
}

pub(super) fn map_unaryop(op: UnaryOp) -> UnaryOpKind {
    match op {
        UnaryOp::UAdd => UnaryOpKind::Pos,
        UnaryOp::USub => UnaryOpKind::Neg,
        UnaryOp::Invert => UnaryOpKind::Invert,
        UnaryOp::Not => UnaryOpKind::Not,
    }
}

pub(super) fn map_cmp(op: CmpOp) -> CmpKind {
    match op {
        CmpOp::Eq => CmpKind::Eq,
        CmpOp::NotEq => CmpKind::NotEq,
        CmpOp::Lt => CmpKind::Lt,
        CmpOp::LtE => CmpKind::LtE,
        CmpOp::Gt => CmpKind::Gt,
        CmpOp::GtE => CmpKind::GtE,
        CmpOp::Is => CmpKind::Is,
        CmpOp::IsNot => CmpKind::IsNot,
        CmpOp::In => CmpKind::In,
        CmpOp::NotIn => CmpKind::NotIn,
    }
}

pub(super) fn extract_docstring(body: &[Stmt]) -> Option<String> {
    let Stmt::Expr(e) = body.first()? else {
        return None;
    };
    let Expr::StringLiteral(s) = &*e.value else {
        return None;
    };
    Some(match s.value.as_utf8() {
        Some(u) => u.to_owned(),
        None => String::from_utf8_lossy(s.value.as_raw_bytes()).into_owned(),
    })
}

pub(super) fn expr_has_nested_scope_or_yield(expr: &Expr) -> bool {
    match expr {
        Expr::Lambda(_)
        | Expr::ListComp(_)
        | Expr::SetComp(_)
        | Expr::DictComp(_)
        | Expr::GeneratorExp(_)
        | Expr::Yield(_)
        | Expr::YieldFrom(_)
        | Expr::Await(_)
        | Expr::NamedExpr(_) => true,
        Expr::BinOp(b) => {
            expr_has_nested_scope_or_yield(&b.left) || expr_has_nested_scope_or_yield(&b.right)
        }
        Expr::UnaryOp(u) => expr_has_nested_scope_or_yield(&u.operand),
        Expr::BoolOp(b) => b.values.iter().any(expr_has_nested_scope_or_yield),
        Expr::Compare(c) => {
            expr_has_nested_scope_or_yield(&c.left)
                || c.comparators.iter().any(expr_has_nested_scope_or_yield)
        }
        Expr::IfExp(i) => {
            expr_has_nested_scope_or_yield(&i.test)
                || expr_has_nested_scope_or_yield(&i.body)
                || expr_has_nested_scope_or_yield(&i.orelse)
        }
        Expr::Call(c) => {
            expr_has_nested_scope_or_yield(&c.func)
                || c.args.iter().any(expr_has_nested_scope_or_yield)
                || c.keywords
                    .iter()
                    .any(|k| expr_has_nested_scope_or_yield(&k.value))
        }
        Expr::Subscript(s) => {
            expr_has_nested_scope_or_yield(&s.value) || expr_has_nested_scope_or_yield(&s.slice)
        }
        Expr::Attribute(a) => expr_has_nested_scope_or_yield(&a.value),
        Expr::Tuple(t) => t.elts.iter().any(expr_has_nested_scope_or_yield),
        Expr::List(l) => l.elts.iter().any(expr_has_nested_scope_or_yield),
        _ => false,
    }
}
