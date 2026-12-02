//! Exact CPython `ast.dump()` serializer for differential testing across Python 3.10–3.14.

use std::fmt::Write;

use pyc_source::{Interner, LineIndex, PythonVersion, SymbolId, TextRange};

use crate::literal::{
    PyStr, StringKind, format_py_bytes_repr, format_py_complex_repr, format_py_float_repr,
    format_py_str_repr,
};
use crate::nodes::{
    Alias, Arg, Arguments, BoolOp, CmpOp, Comprehension, ExceptHandler, Expr, ExprContext,
    HasRange, Keyword, MatchCase, Mod, Operator, Pattern, Singleton, Stmt, TypeIgnore, TypeParam,
    UnaryOp, WithItem,
};

mod expr_dump;

/// Configuration controlling CPython `ast.dump` compatibility.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct AstDumpOptions {
    /// Target Python version (controls `type_params` visibility and default `show_empty`).
    pub version: PythonVersion,
    /// Mirrors `ast.dump(..., include_attributes=True)`.
    pub include_attributes: bool,
    /// Mirrors `ast.dump(..., show_empty=...)`. When `None`, defaults to `version < Py313`.
    pub show_empty: Option<bool>,
}

impl AstDumpOptions {
    /// Creates default `ast.dump` options for `version`.
    pub const fn for_version(version: PythonVersion) -> Self {
        Self {
            version,
            include_attributes: false,
            show_empty: None,
        }
    }

    #[inline]
    fn show_empty(self) -> bool {
        self.show_empty
            .unwrap_or(self.version < PythonVersion::Py313)
    }

    #[inline]
    fn has_type_params_field(self) -> bool {
        self.version >= PythonVersion::Py312
    }

    #[inline]
    fn has_alias_attributes(self) -> bool {
        self.version >= PythonVersion::Py310
    }
}

/// Serializes a [`Mod`] using CPython's exact `ast.dump()` format.
pub fn dump_mod(
    module: &Mod,
    interner: &Interner,
    line_index: Option<&LineIndex>,
    options: AstDumpOptions,
) -> String {
    let mut d = Dumper {
        out: String::with_capacity(256),
        interner,
        line_index,
        options,
    };
    d.write_mod(module);
    d.out
}

struct Dumper<'a> {
    out: String,
    interner: &'a Interner,
    line_index: Option<&'a LineIndex>,
    options: AstDumpOptions,
}

impl Dumper<'_> {
    #[inline]
    fn sep(&mut self, first: &mut bool) {
        if *first {
            *first = false;
        } else {
            self.out.push_str(", ");
        }
    }

    #[inline]
    fn write_py_str(&mut self, s: &str) {
        self.out.push_str(&format_py_str_repr(&PyStr::from_utf8(s)));
    }

    #[inline]
    fn write_sym(&mut self, sym: SymbolId) {
        self.write_py_str(self.interner.resolve(sym));
    }

    fn write_attrs(&mut self, range: TextRange, first: &mut bool) {
        if !self.options.include_attributes {
            return;
        }
        let Some(idx) = self.line_index else {
            return;
        };
        let start = idx.line_col(range.start());
        let end = idx.line_col(range.end());
        self.sep(first);
        let _ = write!(
            self.out,
            "lineno={}, col_offset={}, end_lineno={}, end_col_offset={}",
            start.line, start.col, end.line, end.col
        );
    }

    fn write_list<T>(
        &mut self,
        name: &str,
        items: &[T],
        first: &mut bool,
        mut f: impl FnMut(&mut Self, &T),
    ) {
        if items.is_empty() && !self.options.show_empty() {
            return;
        }
        self.sep(first);
        self.out.push_str(name);
        self.out.push_str("=[");
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            f(self, item);
        }
        self.out.push(']');
    }

    fn write_mod(&mut self, module: &Mod) {
        match module {
            Mod::Module(m) => {
                self.out.push_str("Module(");
                let mut first = true;
                self.write_list("body", &m.body, &mut first, Self::write_stmt);
                self.write_list(
                    "type_ignores",
                    &m.type_ignores,
                    &mut first,
                    Self::write_type_ignore,
                );
                self.out.push(')');
            }
            Mod::Interactive(m) => {
                self.out.push_str("Interactive(");
                let mut first = true;
                self.write_list("body", &m.body, &mut first, Self::write_stmt);
                self.out.push(')');
            }
            Mod::Expression(m) => {
                self.out.push_str("Expression(body=");
                self.write_expr(&m.body);
                self.out.push(')');
            }
            Mod::FunctionType(m) => {
                self.out.push_str("FunctionType(");
                let mut first = true;
                self.write_list("argtypes", &m.argtypes, &mut first, Self::write_expr);
                self.sep(&mut first);
                self.out.push_str("returns=");
                self.write_expr(&m.returns);
                self.out.push(')');
            }
        }
    }

    fn write_type_ignore(&mut self, ti: &TypeIgnore) {
        let lineno = self
            .line_index
            .map(|idx| idx.line_col(ti.range.start()).line)
            .unwrap_or(1);
        let _ = write!(self.out, "TypeIgnore(lineno={lineno}, tag=");
        self.write_py_str(&ti.tag);
        self.out.push(')');
    }

    fn write_stmt(&mut self, stmt: &Stmt) {
        let mut first = true;
        match stmt {
            Stmt::FunctionDef(s) => {
                self.out.push_str(if s.is_async {
                    "AsyncFunctionDef("
                } else {
                    "FunctionDef("
                });
                self.sep(&mut first);
                self.out.push_str("name=");
                self.write_sym(s.name);
                self.sep(&mut first);
                self.out.push_str("args=");
                self.write_arguments(&s.args);
                self.write_list("body", &s.body, &mut first, Self::write_stmt);
                self.write_list(
                    "decorator_list",
                    &s.decorator_list,
                    &mut first,
                    Self::write_expr,
                );
                if let Some(ret) = &s.returns {
                    self.sep(&mut first);
                    self.out.push_str("returns=");
                    self.write_expr(ret);
                }
                if let Some(tc) = &s.type_comment {
                    self.sep(&mut first);
                    self.out.push_str("type_comment=");
                    self.write_py_str(tc);
                }
                if self.options.has_type_params_field() {
                    self.write_list(
                        "type_params",
                        &s.type_params,
                        &mut first,
                        Self::write_type_param,
                    );
                }
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::ClassDef(s) => {
                self.out.push_str("ClassDef(");
                self.sep(&mut first);
                self.out.push_str("name=");
                self.write_sym(s.name);
                self.write_list("bases", &s.bases, &mut first, Self::write_expr);
                self.write_list("keywords", &s.keywords, &mut first, Self::write_keyword);
                self.write_list("body", &s.body, &mut first, Self::write_stmt);
                self.write_list(
                    "decorator_list",
                    &s.decorator_list,
                    &mut first,
                    Self::write_expr,
                );
                if self.options.has_type_params_field() {
                    self.write_list(
                        "type_params",
                        &s.type_params,
                        &mut first,
                        Self::write_type_param,
                    );
                }
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Return(s) => {
                self.out.push_str("Return(");
                if let Some(val) = &s.value {
                    self.sep(&mut first);
                    self.out.push_str("value=");
                    self.write_expr(val);
                }
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Delete(s) => {
                self.out.push_str("Delete(");
                self.write_list("targets", &s.targets, &mut first, Self::write_expr);
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Assign(s) => {
                self.out.push_str("Assign(");
                self.write_list("targets", &s.targets, &mut first, Self::write_expr);
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&s.value);
                if let Some(tc) = &s.type_comment {
                    self.sep(&mut first);
                    self.out.push_str("type_comment=");
                    self.write_py_str(tc);
                }
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::TypeAlias(s) => {
                self.out.push_str("TypeAlias(");
                self.sep(&mut first);
                self.out.push_str("name=");
                self.write_expr(&s.name);
                self.write_list(
                    "type_params",
                    &s.type_params,
                    &mut first,
                    Self::write_type_param,
                );
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&s.value);
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::AugAssign(s) => {
                self.out.push_str("AugAssign(");
                self.sep(&mut first);
                self.out.push_str("target=");
                self.write_expr(&s.target);
                self.sep(&mut first);
                self.out.push_str("op=");
                self.write_operator(s.op);
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&s.value);
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::AnnAssign(s) => {
                self.out.push_str("AnnAssign(");
                self.sep(&mut first);
                self.out.push_str("target=");
                self.write_expr(&s.target);
                self.sep(&mut first);
                self.out.push_str("annotation=");
                self.write_expr(&s.annotation);
                if let Some(val) = &s.value {
                    self.sep(&mut first);
                    self.out.push_str("value=");
                    self.write_expr(val);
                }
                self.sep(&mut first);
                let _ = write!(self.out, "simple={}", u8::from(s.simple));
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::For(s) => {
                self.out
                    .push_str(if s.is_async { "AsyncFor(" } else { "For(" });
                self.sep(&mut first);
                self.out.push_str("target=");
                self.write_expr(&s.target);
                self.sep(&mut first);
                self.out.push_str("iter=");
                self.write_expr(&s.iter);
                self.write_list("body", &s.body, &mut first, Self::write_stmt);
                self.write_list("orelse", &s.orelse, &mut first, Self::write_stmt);
                if let Some(tc) = &s.type_comment {
                    self.sep(&mut first);
                    self.out.push_str("type_comment=");
                    self.write_py_str(tc);
                }
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::While(s) => {
                self.out.push_str("While(");
                self.sep(&mut first);
                self.out.push_str("test=");
                self.write_expr(&s.test);
                self.write_list("body", &s.body, &mut first, Self::write_stmt);
                self.write_list("orelse", &s.orelse, &mut first, Self::write_stmt);
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::If(s) => {
                self.out.push_str("If(");
                self.sep(&mut first);
                self.out.push_str("test=");
                self.write_expr(&s.test);
                self.write_list("body", &s.body, &mut first, Self::write_stmt);
                self.write_list("orelse", &s.orelse, &mut first, Self::write_stmt);
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::With(s) => {
                self.out
                    .push_str(if s.is_async { "AsyncWith(" } else { "With(" });
                self.write_list("items", &s.items, &mut first, Self::write_with_item);
                self.write_list("body", &s.body, &mut first, Self::write_stmt);
                if let Some(tc) = &s.type_comment {
                    self.sep(&mut first);
                    self.out.push_str("type_comment=");
                    self.write_py_str(tc);
                }
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Match(s) => {
                self.out.push_str("Match(");
                self.sep(&mut first);
                self.out.push_str("subject=");
                self.write_expr(&s.subject);
                self.write_list("cases", &s.cases, &mut first, Self::write_match_case);
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Raise(s) => {
                self.out.push_str("Raise(");
                if let Some(exc) = &s.exc {
                    self.sep(&mut first);
                    self.out.push_str("exc=");
                    self.write_expr(exc);
                }
                if let Some(cause) = &s.cause {
                    self.sep(&mut first);
                    self.out.push_str("cause=");
                    self.write_expr(cause);
                }
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Try(s) => {
                self.out
                    .push_str(if s.is_star { "TryStar(" } else { "Try(" });
                self.write_list("body", &s.body, &mut first, Self::write_stmt);
                self.write_list(
                    "handlers",
                    &s.handlers,
                    &mut first,
                    Self::write_except_handler,
                );
                self.write_list("orelse", &s.orelse, &mut first, Self::write_stmt);
                self.write_list("finalbody", &s.finalbody, &mut first, Self::write_stmt);
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Assert(s) => {
                self.out.push_str("Assert(");
                self.sep(&mut first);
                self.out.push_str("test=");
                self.write_expr(&s.test);
                if let Some(msg) = &s.msg {
                    self.sep(&mut first);
                    self.out.push_str("msg=");
                    self.write_expr(msg);
                }
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Import(s) => {
                self.out.push_str("Import(");
                self.write_list("names", &s.names, &mut first, Self::write_alias);
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::ImportFrom(s) => {
                self.out.push_str("ImportFrom(");
                if let Some(module) = s.module {
                    self.sep(&mut first);
                    self.out.push_str("module=");
                    self.write_sym(module);
                }
                self.write_list("names", &s.names, &mut first, Self::write_alias);
                self.sep(&mut first);
                let _ = write!(self.out, "level={}", s.level);
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Global(s) => {
                self.out.push_str("Global(");
                self.write_list("names", &s.names, &mut first, |d, &sym| d.write_sym(sym));
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Nonlocal(s) => {
                self.out.push_str("Nonlocal(");
                self.write_list("names", &s.names, &mut first, |d, &sym| d.write_sym(sym));
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Expr(s) => {
                self.out.push_str("Expr(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&s.value);
                self.write_attrs(s.range, &mut first);
                self.out.push(')');
            }
            Stmt::Pass(r) => {
                self.out.push_str("Pass(");
                self.write_attrs(*r, &mut first);
                self.out.push(')');
            }
            Stmt::Break(r) => {
                self.out.push_str("Break(");
                self.write_attrs(*r, &mut first);
                self.out.push(')');
            }
            Stmt::Continue(r) => {
                self.out.push_str("Continue(");
                self.write_attrs(*r, &mut first);
                self.out.push(')');
            }
            Stmt::Error(r) => {
                self.out.push_str("Error(");
                self.write_attrs(*r, &mut first);
                self.out.push(')');
            }
        }
    }

    fn write_arguments(&mut self, args: &Arguments) {
        self.out.push_str("arguments(");
        let mut first = true;
        self.write_list(
            "posonlyargs",
            &args.posonlyargs,
            &mut first,
            Self::write_arg,
        );
        self.write_list("args", &args.args, &mut first, Self::write_arg);
        if let Some(vararg) = &args.vararg {
            self.sep(&mut first);
            self.out.push_str("vararg=");
            self.write_arg(vararg);
        }
        self.write_list("kwonlyargs", &args.kwonlyargs, &mut first, Self::write_arg);
        self.write_list(
            "kw_defaults",
            &args.kw_defaults,
            &mut first,
            |d, opt| match opt {
                Some(e) => d.write_expr(e),
                None => d.out.push_str("None"),
            },
        );
        if let Some(kwarg) = &args.kwarg {
            self.sep(&mut first);
            self.out.push_str("kwarg=");
            self.write_arg(kwarg);
        }
        self.write_list("defaults", &args.defaults, &mut first, Self::write_expr);
        self.out.push(')');
    }

    fn write_arg(&mut self, arg: &Arg) {
        self.out.push_str("arg(");
        let mut first = true;
        self.sep(&mut first);
        self.out.push_str("arg=");
        self.write_sym(arg.arg);
        if let Some(ann) = &arg.annotation {
            self.sep(&mut first);
            self.out.push_str("annotation=");
            self.write_expr(ann);
        }
        if let Some(tc) = &arg.type_comment {
            self.sep(&mut first);
            self.out.push_str("type_comment=");
            self.write_py_str(tc);
        }
        self.write_attrs(arg.range, &mut first);
        self.out.push(')');
    }

    fn write_keyword(&mut self, kw: &Keyword) {
        self.out.push_str("keyword(");
        let mut first = true;
        if let Some(arg) = kw.arg {
            self.sep(&mut first);
            self.out.push_str("arg=");
            self.write_sym(arg);
        }
        self.sep(&mut first);
        self.out.push_str("value=");
        self.write_expr(&kw.value);
        self.write_attrs(kw.range, &mut first);
        self.out.push(')');
    }

    fn write_alias(&mut self, alias: &Alias) {
        self.out.push_str("alias(");
        let mut first = true;
        self.sep(&mut first);
        self.out.push_str("name=");
        self.write_sym(alias.name);
        if let Some(asname) = alias.asname {
            self.sep(&mut first);
            self.out.push_str("asname=");
            self.write_sym(asname);
        }
        if self.options.has_alias_attributes() {
            self.write_attrs(alias.range, &mut first);
        }
        self.out.push(')');
    }

    fn write_comprehension(&mut self, comp: &Comprehension) {
        self.out.push_str("comprehension(");
        let mut first = true;
        self.sep(&mut first);
        self.out.push_str("target=");
        self.write_expr(&comp.target);
        self.sep(&mut first);
        self.out.push_str("iter=");
        self.write_expr(&comp.iter);
        self.write_list("ifs", &comp.ifs, &mut first, Self::write_expr);
        self.sep(&mut first);
        let _ = write!(self.out, "is_async={}", u8::from(comp.is_async));
        self.out.push(')');
    }

    fn write_except_handler(&mut self, handler: &ExceptHandler) {
        self.out.push_str("ExceptHandler(");
        let mut first = true;
        if let Some(ty) = &handler.type_ {
            self.sep(&mut first);
            self.out.push_str("type=");
            self.write_expr(ty);
        }
        if let Some(name) = handler.name {
            self.sep(&mut first);
            self.out.push_str("name=");
            self.write_sym(name);
        }
        self.write_list("body", &handler.body, &mut first, Self::write_stmt);
        self.write_attrs(handler.range, &mut first);
        self.out.push(')');
    }

    fn write_with_item(&mut self, item: &WithItem) {
        self.out.push_str("withitem(context_expr=");
        self.write_expr(&item.context_expr);
        if let Some(vars) = &item.optional_vars {
            self.out.push_str(", optional_vars=");
            self.write_expr(vars);
        }
        self.out.push(')');
    }

    fn write_match_case(&mut self, case: &MatchCase) {
        self.out.push_str("match_case(");
        let mut first = true;
        self.sep(&mut first);
        self.out.push_str("pattern=");
        self.write_pattern(&case.pattern);
        if let Some(guard) = &case.guard {
            self.sep(&mut first);
            self.out.push_str("guard=");
            self.write_expr(guard);
        }
        self.write_list("body", &case.body, &mut first, Self::write_stmt);
        self.out.push(')');
    }

    fn write_pattern(&mut self, pat: &Pattern) {
        let mut first = true;
        match pat {
            Pattern::MatchValue(p) => {
                self.out.push_str("MatchValue(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&p.value);
                self.write_attrs(p.range, &mut first);
                self.out.push(')');
            }
            Pattern::MatchSingleton(p) => {
                self.out.push_str("MatchSingleton(");
                self.sep(&mut first);
                self.out.push_str(match p.value {
                    Singleton::None => "value=None",
                    Singleton::True => "value=True",
                    Singleton::False => "value=False",
                });
                self.write_attrs(p.range, &mut first);
                self.out.push(')');
            }
            Pattern::MatchSequence(p) => {
                self.out.push_str("MatchSequence(");
                self.write_list("patterns", &p.patterns, &mut first, Self::write_pattern);
                self.write_attrs(p.range, &mut first);
                self.out.push(')');
            }
            Pattern::MatchMapping(p) => {
                self.out.push_str("MatchMapping(");
                self.write_list("keys", &p.keys, &mut first, Self::write_expr);
                self.write_list("patterns", &p.patterns, &mut first, Self::write_pattern);
                if let Some(rest) = p.rest {
                    self.sep(&mut first);
                    self.out.push_str("rest=");
                    self.write_sym(rest);
                }
                self.write_attrs(p.range, &mut first);
                self.out.push(')');
            }
            Pattern::MatchClass(p) => {
                self.out.push_str("MatchClass(");
                self.sep(&mut first);
                self.out.push_str("cls=");
                self.write_expr(&p.cls);
                self.write_list("patterns", &p.patterns, &mut first, Self::write_pattern);
                self.write_list("kwd_attrs", &p.kwd_attrs, &mut first, |d, &sym| {
                    d.write_sym(sym)
                });
                self.write_list(
                    "kwd_patterns",
                    &p.kwd_patterns,
                    &mut first,
                    Self::write_pattern,
                );
                self.write_attrs(p.range, &mut first);
                self.out.push(')');
            }
            Pattern::MatchStar(p) => {
                self.out.push_str("MatchStar(");
                if let Some(name) = p.name {
                    self.sep(&mut first);
                    self.out.push_str("name=");
                    self.write_sym(name);
                }
                self.write_attrs(p.range, &mut first);
                self.out.push(')');
            }
            Pattern::MatchAs(p) => {
                self.out.push_str("MatchAs(");
                if let Some(inner) = &p.pattern {
                    self.sep(&mut first);
                    self.out.push_str("pattern=");
                    self.write_pattern(inner);
                }
                if let Some(name) = p.name {
                    self.sep(&mut first);
                    self.out.push_str("name=");
                    self.write_sym(name);
                }
                self.write_attrs(p.range, &mut first);
                self.out.push(')');
            }
            Pattern::MatchOr(p) => {
                self.out.push_str("MatchOr(");
                self.write_list("patterns", &p.patterns, &mut first, Self::write_pattern);
                self.write_attrs(p.range, &mut first);
                self.out.push(')');
            }
        }
    }

    fn write_type_param(&mut self, tp: &TypeParam) {
        let mut first = true;
        match tp {
            TypeParam::TypeVar(n) => {
                self.out.push_str("TypeVar(");
                self.sep(&mut first);
                self.out.push_str("name=");
                self.write_sym(n.name);
                if let Some(bound) = &n.bound {
                    self.sep(&mut first);
                    self.out.push_str("bound=");
                    self.write_expr(bound);
                }
                if let Some(default) = &n.default_value {
                    self.sep(&mut first);
                    self.out.push_str("default_value=");
                    self.write_expr(default);
                }
                self.write_attrs(n.range, &mut first);
                self.out.push(')');
            }
            TypeParam::ParamSpec(n) => {
                self.out.push_str("ParamSpec(");
                self.sep(&mut first);
                self.out.push_str("name=");
                self.write_sym(n.name);
                if let Some(default) = &n.default_value {
                    self.sep(&mut first);
                    self.out.push_str("default_value=");
                    self.write_expr(default);
                }
                self.write_attrs(n.range, &mut first);
                self.out.push(')');
            }
            TypeParam::TypeVarTuple(n) => {
                self.out.push_str("TypeVarTuple(");
                self.sep(&mut first);
                self.out.push_str("name=");
                self.write_sym(n.name);
                if let Some(default) = &n.default_value {
                    self.sep(&mut first);
                    self.out.push_str("default_value=");
                    self.write_expr(default);
                }
                self.write_attrs(n.range, &mut first);
                self.out.push(')');
            }
        }
    }

    fn write_ctx(&mut self, ctx: ExprContext) {
        self.out.push_str(match ctx {
            ExprContext::Load => "Load()",
            ExprContext::Store => "Store()",
            ExprContext::Del => "Del()",
        });
    }

    fn write_operator(&mut self, op: Operator) {
        self.out.push_str(match op {
            Operator::Add => "Add()",
            Operator::Sub => "Sub()",
            Operator::Mult => "Mult()",
            Operator::MatMult => "MatMult()",
            Operator::Div => "Div()",
            Operator::Mod => "Mod()",
            Operator::Pow => "Pow()",
            Operator::LShift => "LShift()",
            Operator::RShift => "RShift()",
            Operator::BitOr => "BitOr()",
            Operator::BitXor => "BitXor()",
            Operator::BitAnd => "BitAnd()",
            Operator::FloorDiv => "FloorDiv()",
        });
    }

    fn write_cmp_op(&mut self, op: CmpOp) {
        self.out.push_str(match op {
            CmpOp::Eq => "Eq()",
            CmpOp::NotEq => "NotEq()",
            CmpOp::Lt => "Lt()",
            CmpOp::LtE => "LtE()",
            CmpOp::Gt => "Gt()",
            CmpOp::GtE => "GtE()",
            CmpOp::Is => "Is()",
            CmpOp::IsNot => "IsNot()",
            CmpOp::In => "In()",
            CmpOp::NotIn => "NotIn()",
        });
    }
}

/// Ensures `HasRange` is exercised and cleanly available on dumped nodes.
#[inline]
pub fn expr_range(expr: &Expr) -> TextRange {
    expr.range()
}
