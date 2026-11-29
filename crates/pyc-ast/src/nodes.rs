//! Unified Superset AST covering Python 3.0 through 3.14.
//!
//! Compound payloads are boxed so `Vec<Stmt>` and `Vec<Expr>` stay compact and cache-friendly,
//! enforced by compile-time `size_of` assertions at the bottom of this module.

use pyc_source::{PythonVersion, SourceEncoding, SymbolId, TextRange};

use crate::future::FutureFlags;
use crate::literal::{ConversionFlag, IntValue, PyStr, StringKind};

/// Common interface for AST nodes that carry a [`TextRange`].
pub trait HasRange {
    /// Returns the source byte span of this node.
    fn range(&self) -> TextRange;
}

/// Top-level grammar root matching CPython's `mod` sum type in `Parser/Python.asdl`.
#[derive(Clone, PartialEq, Debug)]
pub enum Mod {
    /// File / module input (`mode="exec"`).
    Module(ModModule),
    /// Single interactive input (`mode="single"`).
    Interactive(ModInteractive),
    /// Single expression input (`mode="eval"`).
    Expression(ModExpression),
    /// PEP 484 function type comment (`mode="func_type"`).
    FunctionType(ModFunctionType),
}

/// Parsed Python module (`exec` mode).
#[derive(Clone, PartialEq, Debug)]
pub struct ModModule {
    /// Top-level statements.
    pub body: Vec<Stmt>,
    /// Collected `# type: ignore[...]` comments (when `type_comments=true`).
    pub type_ignores: Vec<TypeIgnore>,
    /// Active `from __future__ import` directives detected in the module header.
    pub future_flags: FutureFlags,
    /// Target Python version used during parsing.
    pub version: PythonVersion,
    /// Source encoding metadata.
    pub encoding: SourceEncoding,
}

/// Parsed interactive statement (`single` mode).
#[derive(Clone, PartialEq, Debug)]
pub struct ModInteractive {
    /// Interactive statement(s).
    pub body: Vec<Stmt>,
}

/// Parsed single expression (`eval` mode).
#[derive(Clone, PartialEq, Debug)]
pub struct ModExpression {
    /// Root expression.
    pub body: Box<Expr>,
}

/// Parsed PEP 484 function type comment (`func_type` mode).
#[derive(Clone, PartialEq, Debug)]
pub struct ModFunctionType {
    /// Parameter type expressions.
    pub argtypes: Vec<Expr>,
    /// Return type expression.
    pub returns: Box<Expr>,
}

/// A `# type: ignore[...]` record.
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct TypeIgnore {
    /// Source span of the `# type: ignore...` comment.
    pub range: TextRange,
    /// Trailing tag text after `ignore` (may be empty).
    pub tag: Box<str>,
}

/// Unified Python statement (24 consolidated Python 3.0–3.14 variants + `Error` recovery node).
#[derive(Clone, PartialEq, Debug)]
pub enum Stmt {
    /// `def` or `async def` (unified via `is_async`).
    FunctionDef(Box<StmtFunctionDef>),
    /// `class`.
    ClassDef(Box<StmtClassDef>),
    /// `return [expr]`.
    Return(Box<StmtReturn>),
    /// `del targets`.
    Delete(Box<StmtDelete>),
    /// `t1 = t2 = value`.
    Assign(Box<StmtAssign>),
    /// PEP 695 `type Alias[T] = value` (3.12+).
    TypeAlias(Box<StmtTypeAlias>),
    /// `target op= value`.
    AugAssign(Box<StmtAugAssign>),
    /// PEP 526 `target: annotation [= value]` (3.6+).
    AnnAssign(Box<StmtAnnAssign>),
    /// `for` or `async for` (unified via `is_async`).
    For(Box<StmtFor>),
    /// `while test: body [else: orelse]`.
    While(Box<StmtWhile>),
    /// `if test: body [elif ... / else: orelse]`.
    If(Box<StmtIf>),
    /// `with` or `async with` (unified via `is_async`).
    With(Box<StmtWith>),
    /// PEP 634 `match subject: cases` (3.10+).
    Match(Box<StmtMatch>),
    /// `raise [exc [from cause]]`.
    Raise(Box<StmtRaise>),
    /// `try ... except` or `try ... except*` (unified via `is_star`).
    Try(Box<StmtTry>),
    /// `assert test [, msg]`.
    Assert(Box<StmtAssert>),
    /// `import names`.
    Import(Box<StmtImport>),
    /// `from [.][module] import names`.
    ImportFrom(Box<StmtImportFrom>),
    /// `global names`.
    Global(Box<StmtGlobal>),
    /// `nonlocal names`.
    Nonlocal(Box<StmtNonlocal>),
    /// Expression statement.
    Expr(Box<StmtExpr>),
    /// `pass`.
    Pass(TextRange),
    /// `break`.
    Break(TextRange),
    /// `continue`.
    Continue(TextRange),
    /// Error recovery placeholder (only produced when recovery encounters invalid syntax).
    Error(TextRange),
}

impl HasRange for Stmt {
    fn range(&self) -> TextRange {
        match self {
            Self::FunctionDef(n) => n.range,
            Self::ClassDef(n) => n.range,
            Self::Return(n) => n.range,
            Self::Delete(n) => n.range,
            Self::Assign(n) => n.range,
            Self::TypeAlias(n) => n.range,
            Self::AugAssign(n) => n.range,
            Self::AnnAssign(n) => n.range,
            Self::For(n) => n.range,
            Self::While(n) => n.range,
            Self::If(n) => n.range,
            Self::With(n) => n.range,
            Self::Match(n) => n.range,
            Self::Raise(n) => n.range,
            Self::Try(n) => n.range,
            Self::Assert(n) => n.range,
            Self::Import(n) => n.range,
            Self::ImportFrom(n) => n.range,
            Self::Global(n) => n.range,
            Self::Nonlocal(n) => n.range,
            Self::Expr(n) => n.range,
            Self::Pass(r) | Self::Break(r) | Self::Continue(r) | Self::Error(r) => *r,
        }
    }
}

/// `def` / `async def` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtFunctionDef {
    pub range: TextRange,
    pub is_async: bool,
    pub name: SymbolId,
    pub name_range: TextRange,
    pub type_params: Vec<TypeParam>,
    pub args: Box<Arguments>,
    pub body: Vec<Stmt>,
    pub decorator_list: Vec<Expr>,
    pub returns: Option<Box<Expr>>,
    pub type_comment: Option<Box<str>>,
}

/// `class` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtClassDef {
    pub range: TextRange,
    pub name: SymbolId,
    pub name_range: TextRange,
    pub type_params: Vec<TypeParam>,
    pub bases: Vec<Expr>,
    pub keywords: Vec<Keyword>,
    pub body: Vec<Stmt>,
    pub decorator_list: Vec<Expr>,
}

/// `return` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtReturn {
    pub range: TextRange,
    pub value: Option<Box<Expr>>,
}

/// `del` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtDelete {
    pub range: TextRange,
    pub targets: Vec<Expr>,
}

/// Assignment statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtAssign {
    pub range: TextRange,
    pub targets: Vec<Expr>,
    pub value: Box<Expr>,
    pub type_comment: Option<Box<str>>,
}

/// PEP 695 `type` alias statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtTypeAlias {
    pub range: TextRange,
    pub name: Box<Expr>,
    pub type_params: Vec<TypeParam>,
    pub value: Box<Expr>,
}

/// Augmented assignment statement payload (`target op= value`).
#[derive(Clone, PartialEq, Debug)]
pub struct StmtAugAssign {
    pub range: TextRange,
    pub target: Box<Expr>,
    pub op: Operator,
    pub value: Box<Expr>,
}

/// PEP 526 annotated assignment payload (`target: annotation [= value]`).
#[derive(Clone, PartialEq, Debug)]
pub struct StmtAnnAssign {
    pub range: TextRange,
    pub target: Box<Expr>,
    pub annotation: Box<Expr>,
    pub value: Option<Box<Expr>>,
    /// `true` iff `target` is an unparenthesized `Name` (CPython `simple=1`).
    pub simple: bool,
}

/// `for` / `async for` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtFor {
    pub range: TextRange,
    pub is_async: bool,
    pub target: Box<Expr>,
    pub iter: Box<Expr>,
    pub body: Vec<Stmt>,
    pub orelse: Vec<Stmt>,
    pub type_comment: Option<Box<str>>,
}

/// `while` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtWhile {
    pub range: TextRange,
    pub test: Box<Expr>,
    pub body: Vec<Stmt>,
    pub orelse: Vec<Stmt>,
}

/// `if` / `elif` / `else` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtIf {
    pub range: TextRange,
    pub test: Box<Expr>,
    pub body: Vec<Stmt>,
    pub orelse: Vec<Stmt>,
}

/// `with` / `async with` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtWith {
    pub range: TextRange,
    pub is_async: bool,
    pub items: Vec<WithItem>,
    pub body: Vec<Stmt>,
    pub type_comment: Option<Box<str>>,
}

/// Single `context_expr [as optional_vars]` item in a `with` statement.
#[derive(Clone, PartialEq, Debug)]
pub struct WithItem {
    pub context_expr: Expr,
    pub optional_vars: Option<Expr>,
}

/// PEP 634 `match` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtMatch {
    pub range: TextRange,
    pub subject: Box<Expr>,
    pub cases: Vec<MatchCase>,
}

/// Single `case pattern [if guard]: body` arm inside `StmtMatch`.
#[derive(Clone, PartialEq, Debug)]
pub struct MatchCase {
    pub pattern: Pattern,
    pub guard: Option<Expr>,
    pub body: Vec<Stmt>,
}

/// `raise` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtRaise {
    pub range: TextRange,
    pub exc: Option<Box<Expr>>,
    pub cause: Option<Box<Expr>>,
}

/// `try ... except` or `try ... except*` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtTry {
    pub range: TextRange,
    /// `true` for PEP 654 `TryStar` (`except*`).
    pub is_star: bool,
    pub body: Vec<Stmt>,
    pub handlers: Vec<ExceptHandler>,
    pub orelse: Vec<Stmt>,
    pub finalbody: Vec<Stmt>,
}

/// Single `except [type [as name]]: body` clause.
#[derive(Clone, PartialEq, Debug)]
pub struct ExceptHandler {
    pub range: TextRange,
    pub type_: Option<Box<Expr>>,
    pub name: Option<SymbolId>,
    pub name_range: Option<TextRange>,
    pub body: Vec<Stmt>,
}

impl HasRange for ExceptHandler {
    fn range(&self) -> TextRange {
        self.range
    }
}

/// `assert` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtAssert {
    pub range: TextRange,
    pub test: Box<Expr>,
    pub msg: Option<Box<Expr>>,
}

/// `import` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtImport {
    pub range: TextRange,
    pub names: Vec<Alias>,
}

/// `from ... import ...` statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtImportFrom {
    pub range: TextRange,
    pub module: Option<SymbolId>,
    pub names: Vec<Alias>,
    pub level: u32,
}

/// Single imported name `name [as asname]`.
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct Alias {
    pub range: TextRange,
    pub name: SymbolId,
    pub asname: Option<SymbolId>,
}

impl HasRange for Alias {
    fn range(&self) -> TextRange {
        self.range
    }
}

/// `global` statement payload.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct StmtGlobal {
    pub range: TextRange,
    pub names: Vec<SymbolId>,
}

/// `nonlocal` statement payload.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct StmtNonlocal {
    pub range: TextRange,
    pub names: Vec<SymbolId>,
}

/// Expression statement payload.
#[derive(Clone, PartialEq, Debug)]
pub struct StmtExpr {
    pub range: TextRange,
    pub value: Box<Expr>,
}

/// Expression evaluation / target context (`Load`, `Store`, `Del`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub enum ExprContext {
    #[default]
    Load,
    Store,
    Del,
}

/// Boolean operator (`and`, `or`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum BoolOp {
    And,
    Or,
}

/// Binary arithmetic / bitwise / matrix operator.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum Operator {
    Add,
    Sub,
    Mult,
    MatMult,
    Div,
    Mod,
    Pow,
    LShift,
    RShift,
    BitOr,
    BitXor,
    BitAnd,
    FloorDiv,
}

/// Unary operator.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum UnaryOp {
    Invert,
    Not,
    UAdd,
    USub,
}

/// Comparison operator.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum CmpOp {
    Eq,
    NotEq,
    Lt,
    LtE,
    Gt,
    GtE,
    Is,
    IsNot,
    In,
    NotIn,
}

/// Unified Python expression (1-to-1 isomorphism with CPython 3.14 `expr` + typed constant variants).
#[derive(Clone, PartialEq, Debug)]
pub enum Expr {
    BoolOp(Box<ExprBoolOp>),
    NamedExpr(Box<ExprNamedExpr>),
    BinOp(Box<ExprBinOp>),
    UnaryOp(Box<ExprUnaryOp>),
    Lambda(Box<ExprLambda>),
    IfExp(Box<ExprIfExp>),
    Dict(Box<ExprDict>),
    Set(Box<ExprSet>),
    ListComp(Box<ExprListComp>),
    SetComp(Box<ExprSetComp>),
    DictComp(Box<ExprDictComp>),
    GeneratorExp(Box<ExprGeneratorExp>),
    Await(Box<ExprAwait>),
    Yield(Box<ExprYield>),
    YieldFrom(Box<ExprYieldFrom>),
    Compare(Box<ExprCompare>),
    Call(Box<ExprCall>),
    FormattedValue(Box<ExprFormattedValue>),
    Interpolation(Box<ExprInterpolation>),
    JoinedStr(Box<ExprJoinedStr>),
    TemplateStr(Box<ExprTemplateStr>),
    // Typed constant literal variants (isomorphic to CPython `ast.Constant`).
    BoolLiteral(ExprBoolLiteral),
    NoneLiteral(TextRange),
    EllipsisLiteral(TextRange),
    IntLiteral(Box<ExprIntLiteral>),
    FloatLiteral(ExprFloatLiteral),
    ComplexLiteral(ExprComplexLiteral),
    StringLiteral(Box<ExprStringLiteral>),
    BytesLiteral(Box<ExprBytesLiteral>),
    // Access, unpacking, containers, slices.
    Attribute(Box<ExprAttribute>),
    Subscript(Box<ExprSubscript>),
    Starred(Box<ExprStarred>),
    Name(ExprName),
    List(Box<ExprList>),
    Tuple(Box<ExprTuple>),
    Slice(Box<ExprSlice>),
    /// Error recovery placeholder.
    Error(TextRange),
}

impl HasRange for Expr {
    fn range(&self) -> TextRange {
        match self {
            Self::BoolOp(n) => n.range,
            Self::NamedExpr(n) => n.range,
            Self::BinOp(n) => n.range,
            Self::UnaryOp(n) => n.range,
            Self::Lambda(n) => n.range,
            Self::IfExp(n) => n.range,
            Self::Dict(n) => n.range,
            Self::Set(n) => n.range,
            Self::ListComp(n) => n.range,
            Self::SetComp(n) => n.range,
            Self::DictComp(n) => n.range,
            Self::GeneratorExp(n) => n.range,
            Self::Await(n) => n.range,
            Self::Yield(n) => n.range,
            Self::YieldFrom(n) => n.range,
            Self::Compare(n) => n.range,
            Self::Call(n) => n.range,
            Self::FormattedValue(n) => n.range,
            Self::Interpolation(n) => n.range,
            Self::JoinedStr(n) => n.range,
            Self::TemplateStr(n) => n.range,
            Self::BoolLiteral(n) => n.range,
            Self::NoneLiteral(r) | Self::EllipsisLiteral(r) | Self::Error(r) => *r,
            Self::IntLiteral(n) => n.range,
            Self::FloatLiteral(n) => n.range,
            Self::ComplexLiteral(n) => n.range,
            Self::StringLiteral(n) => n.range,
            Self::BytesLiteral(n) => n.range,
            Self::Attribute(n) => n.range,
            Self::Subscript(n) => n.range,
            Self::Starred(n) => n.range,
            Self::Name(n) => n.range,
            Self::List(n) => n.range,
            Self::Tuple(n) => n.range,
            Self::Slice(n) => n.range,
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprBoolOp {
    pub range: TextRange,
    pub op: BoolOp,
    pub values: Vec<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprNamedExpr {
    pub range: TextRange,
    pub target: Box<Expr>,
    pub value: Box<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprBinOp {
    pub range: TextRange,
    pub left: Box<Expr>,
    pub op: Operator,
    pub right: Box<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprUnaryOp {
    pub range: TextRange,
    pub op: UnaryOp,
    pub operand: Box<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprLambda {
    pub range: TextRange,
    pub args: Box<Arguments>,
    pub body: Box<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprIfExp {
    pub range: TextRange,
    pub test: Box<Expr>,
    pub body: Box<Expr>,
    pub orelse: Box<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprDict {
    pub range: TextRange,
    /// `None` entry denotes `**mapping` unpacking (PEP 448).
    pub keys: Vec<Option<Expr>>,
    pub values: Vec<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprSet {
    pub range: TextRange,
    pub elts: Vec<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Comprehension {
    pub target: Expr,
    pub iter: Expr,
    pub ifs: Vec<Expr>,
    pub is_async: bool,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprListComp {
    pub range: TextRange,
    pub elt: Box<Expr>,
    pub generators: Vec<Comprehension>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprSetComp {
    pub range: TextRange,
    pub elt: Box<Expr>,
    pub generators: Vec<Comprehension>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprDictComp {
    pub range: TextRange,
    pub key: Box<Expr>,
    pub value: Box<Expr>,
    pub generators: Vec<Comprehension>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprGeneratorExp {
    pub range: TextRange,
    pub elt: Box<Expr>,
    pub generators: Vec<Comprehension>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprAwait {
    pub range: TextRange,
    pub value: Box<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprYield {
    pub range: TextRange,
    pub value: Option<Box<Expr>>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprYieldFrom {
    pub range: TextRange,
    pub value: Box<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprCompare {
    pub range: TextRange,
    pub left: Box<Expr>,
    pub ops: Vec<CmpOp>,
    pub comparators: Vec<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprCall {
    pub range: TextRange,
    pub func: Box<Expr>,
    pub args: Vec<Expr>,
    pub keywords: Vec<Keyword>,
}

/// Keyword argument `arg=value` or `**value` (`arg: None`).
#[derive(Clone, PartialEq, Debug)]
pub struct Keyword {
    pub range: TextRange,
    pub arg: Option<SymbolId>,
    pub value: Expr,
}

impl HasRange for Keyword {
    fn range(&self) -> TextRange {
        self.range
    }
}

/// F-string interpolation field `{value[!conversion][:format_spec]}`.
#[derive(Clone, PartialEq, Debug)]
pub struct ExprFormattedValue {
    pub range: TextRange,
    pub value: Box<Expr>,
    pub conversion: ConversionFlag,
    pub format_spec: Option<Box<Expr>>,
}

/// PEP 750 t-string interpolation field `{value[!conversion][:format_spec]}` with captured `str`.
#[derive(Clone, PartialEq, Debug)]
pub struct ExprInterpolation {
    pub range: TextRange,
    pub value: Box<Expr>,
    /// Unstripped, comment-stripped expression source text (before `=` in debug mode).
    pub expr_str: PyStr,
    pub conversion: ConversionFlag,
    pub format_spec: Option<Box<Expr>>,
}

/// F-string sequence (`JoinedStr`).
#[derive(Clone, PartialEq, Debug)]
pub struct ExprJoinedStr {
    pub range: TextRange,
    pub values: Vec<Expr>,
}

/// PEP 750 template string sequence (`TemplateStr`).
#[derive(Clone, PartialEq, Debug)]
pub struct ExprTemplateStr {
    pub range: TextRange,
    pub values: Vec<Expr>,
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct ExprBoolLiteral {
    pub range: TextRange,
    pub value: bool,
}

#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct ExprIntLiteral {
    pub range: TextRange,
    pub value: IntValue,
}

#[derive(Copy, Clone, PartialEq, Debug)]
pub struct ExprFloatLiteral {
    pub range: TextRange,
    pub value: f64,
}

#[derive(Copy, Clone, PartialEq, Debug)]
pub struct ExprComplexLiteral {
    pub range: TextRange,
    pub imag: f64,
}

#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct ExprStringLiteral {
    pub range: TextRange,
    pub value: PyStr,
    pub kind: StringKind,
}

#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct ExprBytesLiteral {
    pub range: TextRange,
    pub value: Box<[u8]>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprAttribute {
    pub range: TextRange,
    pub value: Box<Expr>,
    pub attr: SymbolId,
    pub ctx: ExprContext,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprSubscript {
    pub range: TextRange,
    pub value: Box<Expr>,
    pub slice: Box<Expr>,
    pub ctx: ExprContext,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprStarred {
    pub range: TextRange,
    pub value: Box<Expr>,
    pub ctx: ExprContext,
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct ExprName {
    pub range: TextRange,
    pub id: SymbolId,
    pub ctx: ExprContext,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprList {
    pub range: TextRange,
    pub elts: Vec<Expr>,
    pub ctx: ExprContext,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprTuple {
    pub range: TextRange,
    pub elts: Vec<Expr>,
    pub ctx: ExprContext,
    /// Preserves whether the tuple was explicitly wrapped in `(...)` (used for PEP 758 gating
    /// and `AnnAssign.simple` / parenthesized target checks).
    pub parenthesized: bool,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ExprSlice {
    pub range: TextRange,
    pub lower: Option<Box<Expr>>,
    pub upper: Option<Box<Expr>>,
    pub step: Option<Box<Expr>>,
}

/// Function / lambda parameter list matching `arguments` in `Python.asdl`.
#[derive(Clone, PartialEq, Default, Debug)]
pub struct Arguments {
    pub posonlyargs: Vec<Arg>,
    pub args: Vec<Arg>,
    pub vararg: Option<Box<Arg>>,
    pub kwonlyargs: Vec<Arg>,
    pub kw_defaults: Vec<Option<Expr>>,
    pub kwarg: Option<Box<Arg>>,
    pub defaults: Vec<Expr>,
}

/// Single function parameter (`arg`).
#[derive(Clone, PartialEq, Debug)]
pub struct Arg {
    pub range: TextRange,
    pub arg: SymbolId,
    pub annotation: Option<Box<Expr>>,
    pub type_comment: Option<Box<str>>,
}

impl HasRange for Arg {
    fn range(&self) -> TextRange {
        self.range
    }
}

/// PEP 634 structural pattern matching patterns (Python 3.10+).
#[derive(Clone, PartialEq, Debug)]
pub enum Pattern {
    MatchValue(Box<PatternMatchValue>),
    MatchSingleton(PatternMatchSingleton),
    MatchSequence(Box<PatternMatchSequence>),
    MatchMapping(Box<PatternMatchMapping>),
    MatchClass(Box<PatternMatchClass>),
    MatchStar(PatternMatchStar),
    MatchAs(Box<PatternMatchAs>),
    MatchOr(Box<PatternMatchOr>),
}

impl HasRange for Pattern {
    fn range(&self) -> TextRange {
        match self {
            Self::MatchValue(n) => n.range,
            Self::MatchSingleton(n) => n.range,
            Self::MatchSequence(n) => n.range,
            Self::MatchMapping(n) => n.range,
            Self::MatchClass(n) => n.range,
            Self::MatchStar(n) => n.range,
            Self::MatchAs(n) => n.range,
            Self::MatchOr(n) => n.range,
        }
    }
}

/// Singleton value inside [`PatternMatchSingleton`].
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum Singleton {
    None,
    True,
    False,
}

#[derive(Clone, PartialEq, Debug)]
pub struct PatternMatchValue {
    pub range: TextRange,
    pub value: Box<Expr>,
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct PatternMatchSingleton {
    pub range: TextRange,
    pub value: Singleton,
}

#[derive(Clone, PartialEq, Debug)]
pub struct PatternMatchSequence {
    pub range: TextRange,
    pub patterns: Vec<Pattern>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct PatternMatchMapping {
    pub range: TextRange,
    pub keys: Vec<Expr>,
    pub patterns: Vec<Pattern>,
    pub rest: Option<SymbolId>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct PatternMatchClass {
    pub range: TextRange,
    pub cls: Box<Expr>,
    pub patterns: Vec<Pattern>,
    pub kwd_attrs: Vec<SymbolId>,
    pub kwd_patterns: Vec<Pattern>,
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct PatternMatchStar {
    pub range: TextRange,
    pub name: Option<SymbolId>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct PatternMatchAs {
    pub range: TextRange,
    pub pattern: Option<Box<Pattern>>,
    pub name: Option<SymbolId>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct PatternMatchOr {
    pub range: TextRange,
    pub patterns: Vec<Pattern>,
}

/// PEP 695 / PEP 696 type parameters (Python 3.12+ / defaults 3.13+).
#[derive(Clone, PartialEq, Debug)]
pub enum TypeParam {
    TypeVar(Box<TypeParamTypeVar>),
    ParamSpec(Box<TypeParamParamSpec>),
    TypeVarTuple(Box<TypeParamTypeVarTuple>),
}

impl HasRange for TypeParam {
    fn range(&self) -> TextRange {
        match self {
            Self::TypeVar(n) => n.range,
            Self::ParamSpec(n) => n.range,
            Self::TypeVarTuple(n) => n.range,
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct TypeParamTypeVar {
    pub range: TextRange,
    pub name: SymbolId,
    pub bound: Option<Box<Expr>>,
    pub default_value: Option<Box<Expr>>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct TypeParamParamSpec {
    pub range: TextRange,
    pub name: SymbolId,
    pub default_value: Option<Box<Expr>>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct TypeParamTypeVarTuple {
    pub range: TextRange,
    pub name: SymbolId,
    pub default_value: Option<Box<Expr>>,
}

// Compile-time data-oriented layout guards.
const _: () = assert!(std::mem::size_of::<Stmt>() <= 16);
const _: () = assert!(std::mem::size_of::<Expr>() <= 24);
const _: () = assert!(std::mem::size_of::<Pattern>() <= 16);
const _: () = assert!(std::mem::size_of::<TypeParam>() <= 16);
