//! Core SSA IR data structures: machine types, instructions, basic blocks, functions, and modules.

use std::fmt;

mod op;

pub use self::op::IrOp;

/// Compact SSA value handle within an [`IrFunction`].
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct ValueId(pub u32);

/// Compact basic block handle within an [`IrFunction`].
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct BlockId(pub u32);

/// Compact local variable slot handle within an [`IrFunction`].
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct LocalId(pub u32);

/// Compact function handle within an [`IrModule`].
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct FuncId(pub u32);

impl ValueId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl BlockId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl LocalId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl FuncId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Low-level machine representation type of an SSA value or local slot.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum IrType {
    /// Unboxed native 64-bit signed integer (`i64`).
    Int64,
    /// Unboxed native IEEE-754 double (`f64`).
    Float64,
    /// Unboxed native boolean (`i8`: 0 or 1).
    Bool,
    /// 64-bit NaN-boxed `PyVal(u64)` dynamic Python value.
    Dyn,
}

impl IrType {
    /// Lattice join of two types for static type inference.
    #[inline]
    pub const fn join(self, other: Self) -> Self {
        if self as u8 == other as u8 {
            self
        } else {
            Self::Dyn
        }
    }
}

impl fmt::Display for IrType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Int64 => "i64",
            Self::Float64 => "f64",
            Self::Bool => "bool",
            Self::Dyn => "dyn",
        })
    }
}

/// Binary operator kind for dynamic and unboxed arithmetic/bitwise ops.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum BinOpKind {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    MatMult,
    BitAnd,
    BitOr,
    BitXor,
    LShift,
    RShift,
}

/// Unary operator kind.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum UnaryOpKind {
    Pos,
    Neg,
    Invert,
    Not,
}

/// Comparison operator kind.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum CmpKind {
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

/// Local variable slot declaration inside an [`IrFunction`].
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct LocalDecl {
    pub id: LocalId,
    pub name: String,
    pub ty: IrType,
    /// Optional PEP 484 type annotation hint (`int`, `float`, `bool`, etc.).
    pub annotated_ty: Option<IrType>,
    /// True if this slot is a parameter of the function.
    pub is_param: bool,
    /// True if this variable is captured by an inner closure (stored via heap cell).
    pub is_cell: bool,
}

/// Single SSA instruction producing an [`IrInst::result`] of type [`IrInst::ty`].
#[derive(Clone, PartialEq, Debug)]
pub struct IrInst {
    pub result: ValueId,
    pub ty: IrType,
    pub op: IrOp,
}

/// Native C ABI value kinds understood by [`IrOp::CallNative`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum NativeTy {
    Void,
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    /// Opaque machine pointer carried as an `i64` (handles, `void*`).
    Ptr,
    /// `const char*` argument (`str` -> NUL-terminated UTF-8) or result (`char*` -> `str`).
    CStr,
    /// Contiguous byte buffer (`bytes`/`bytearray`/`memoryview`/`array('B')`).
    BufU8,
    /// Contiguous `int32` buffer (`array('i')`).
    BufI32,
    /// Contiguous `int64` buffer (`array('q')` / `list[int]`).
    BufI64,
    /// Contiguous `float` buffer (`array('f')`).
    BufF32,
    /// Contiguous `double` buffer (`array('d')` / `list[float]` / `memoryview`).
    BufF64,
}

impl NativeTy {
    /// Parses a signature token (`"i32"`, `"f64"`, `"cstr"`, `"buf_f64"`, ...).
    #[must_use]
    pub fn parse(tok: &str) -> Option<Self> {
        Some(match tok.trim() {
            "void" => Self::Void,
            "bool" => Self::Bool,
            "i8" => Self::I8,
            "i16" => Self::I16,
            "i32" => Self::I32,
            "i64" => Self::I64,
            "u8" => Self::U8,
            "u16" => Self::U16,
            "u32" => Self::U32,
            "u64" => Self::U64,
            "f32" => Self::F32,
            "f64" => Self::F64,
            "ptr" => Self::Ptr,
            "cstr" => Self::CStr,
            "buf_u8" => Self::BufU8,
            "buf_i32" => Self::BufI32,
            "buf_i64" => Self::BufI64,
            "buf_f32" => Self::BufF32,
            "buf_f64" => Self::BufF64,
            _ => return None,
        })
    }

    /// IR type of a native call result (or of an argument register once converted).
    #[must_use]
    pub fn result_ir_type(self) -> IrType {
        match self {
            Self::Void | Self::CStr => IrType::Dyn,
            Self::Bool => IrType::Bool,
            Self::F32 | Self::F64 => IrType::Float64,
            _ => IrType::Int64,
        }
    }

    /// Stable numeric code shared with the runtime conversion helpers.
    #[must_use]
    pub fn code(self) -> u8 {
        match self {
            Self::Void => 0,
            Self::Bool => 1,
            Self::I8 => 2,
            Self::I16 => 3,
            Self::I32 => 4,
            Self::I64 => 5,
            Self::U8 => 6,
            Self::U16 => 7,
            Self::U32 => 8,
            Self::U64 => 9,
            Self::F32 => 10,
            Self::F64 => 11,
            Self::Ptr => 12,
            Self::CStr => 13,
            Self::BufU8 => 14,
            Self::BufI32 => 15,
            Self::BufI64 => 16,
            Self::BufF32 => 17,
            Self::BufF64 => 18,
        }
    }

    /// Whether the value is an integer-class scalar passed as an integer register.
    #[must_use]
    pub fn is_int_class(self) -> bool {
        matches!(
            self,
            Self::Bool
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::Ptr
        )
    }

    /// Whether the value is passed as a pointer-class argument converted from a Python object.
    #[must_use]
    pub fn is_pointer_class(self) -> bool {
        matches!(
            self,
            Self::CStr | Self::BufU8 | Self::BufI32 | Self::BufI64 | Self::BufF32 | Self::BufF64
        )
    }

    /// Whether the integer width is signed.
    #[must_use]
    pub fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// Bit width of integer-class values.
    #[must_use]
    pub fn int_bits(self) -> u32 {
        match self {
            Self::Bool | Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 => 16,
            Self::I32 | Self::U32 => 32,
            _ => 64,
        }
    }
}

/// Pure IEEE-754 unary libm intrinsic operations (guarded at IR level for exact CPython domain/overflow errors).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum MathUnaryOp {
    Sin,
    Cos,
    Tan,
    Exp,
    Log,
    Floor,
    Ceil,
    Fabs,
}

/// Pure IEEE-754 binary libm intrinsic operations (guarded at IR level for exact CPython domain/overflow errors).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum MathBinaryOp {
    Hypot,
    Pow,
}

/// Basic block control-flow terminator with Cranelift/MLIR-style edge arguments.
#[derive(Clone, Eq, PartialEq, Debug)]
pub enum Terminator {
    Jump(BlockId, Vec<ValueId>),
    Branch {
        cond: ValueId,
        then_bb: BlockId,
        then_args: Vec<ValueId>,
        else_bb: BlockId,
        else_args: Vec<ValueId>,
    },
    Return(ValueId),
    Unreachable,
}

impl Terminator {
    /// Creates an unconditional jump with zero block arguments.
    #[inline]
    pub const fn jump(target: BlockId) -> Self {
        Self::Jump(target, Vec::new())
    }

    /// Creates a conditional branch with zero block arguments on both edges.
    #[inline]
    pub const fn branch(cond: ValueId, then_bb: BlockId, else_bb: BlockId) -> Self {
        Self::Branch {
            cond,
            then_bb,
            then_args: Vec::new(),
            else_bb,
            else_args: Vec::new(),
        }
    }

    /// Visits every [`ValueId`] read by this terminator (condition, return value, and edge args).
    #[inline]
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Jump(_, args) => {
                for &a in args {
                    f(a);
                }
            }
            Self::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                f(*cond);
                for &a in then_args {
                    f(a);
                }
                for &a in else_args {
                    f(a);
                }
            }
            Self::Return(v) => f(*v),
            Self::Unreachable => {}
        }
    }

    /// Rewrites every [`ValueId`] read by this terminator using `f`.
    #[inline]
    pub fn rewrite_uses(&mut self, mut f: impl FnMut(ValueId) -> ValueId) {
        match self {
            Self::Jump(_, args) => {
                for a in args {
                    *a = f(*a);
                }
            }
            Self::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                *cond = f(*cond);
                for a in then_args {
                    *a = f(*a);
                }
                for a in else_args {
                    *a = f(*a);
                }
            }
            Self::Return(v) => *v = f(*v),
            Self::Unreachable => {}
        }
    }

    /// Visits every outgoing CFG successor `(target_block, edge_args)`.
    #[inline]
    pub fn for_each_edge<'a>(&'a self, mut f: impl FnMut(BlockId, &'a [ValueId])) {
        match self {
            Self::Jump(t, args) => f(*t, args),
            Self::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                f(*then_bb, then_args);
                f(*else_bb, else_args);
            }
            Self::Return(_) | Self::Unreachable => {}
        }
    }

    /// Visits every outgoing CFG successor block ID.
    #[inline]
    pub fn for_each_succ(&self, mut f: impl FnMut(BlockId)) {
        match self {
            Self::Jump(t, _) => f(*t),
            Self::Branch {
                then_bb, else_bb, ..
            } => {
                f(*then_bb);
                f(*else_bb);
            }
            Self::Return(_) | Self::Unreachable => {}
        }
    }

    /// Remaps outgoing target block IDs in place using `f`.
    #[inline]
    pub fn remap_blocks(&mut self, mut f: impl FnMut(BlockId) -> BlockId) {
        match self {
            Self::Jump(t, _) => *t = f(*t),
            Self::Branch {
                then_bb, else_bb, ..
            } => {
                *then_bb = f(*then_bb);
                *else_bb = f(*else_bb);
            }
            Self::Return(_) | Self::Unreachable => {}
        }
    }
}

/// Single basic block inside an [`IrFunction`].
#[derive(Clone, PartialEq, Debug)]
pub struct BasicBlock {
    pub id: BlockId,
    /// SSA phi parameters received from incoming predecessor edges.
    pub params: Vec<(ValueId, IrType)>,
    pub insts: Vec<IrInst>,
    pub terminator: Terminator,
}

/// Descriptor for a single user-visible local variable in a function's [`FrameLayout`].
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct FrameLocalDesc {
    pub local_id: LocalId,
    pub name: String,
    pub is_cell: bool,
}

/// Optional frame-local descriptor table emitted ONLY for functions flagged by escape analysis
/// (`locals()`, `eval()`, `exec()`, `sys._getframe()`, `inspect.*`) or compiled with `--trace` / `-g`.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct FrameLayout {
    pub locals: Vec<FrameLocalDesc>,
}

/// Compiled function (or module top-level / class body / comprehension body) in CFG+SSA form.
#[derive(Clone, PartialEq, Debug)]
pub struct IrFunction {
    pub id: FuncId,
    pub name: String,
    /// Parameter machine types (initially `Dyn`, specialized to `Int64`/`Float64`/`Bool` in Phase 4!).
    pub param_types: Vec<IrType>,
    /// Parameter names (for keyword-argument binding at dynamic call sites).
    pub param_names: Vec<String>,
    /// Optional PEP 484 return type annotation hint.
    pub annotated_return: Option<IrType>,
    /// True when `float` / `int` / `bool` are never rebound at module level, so a one-argument
    /// `LoadGlobal` call of those names is the builtin coercion and may be folded on scalar values.
    pub builtin_coercions: bool,
    /// Actual return machine type (initially `Dyn`, refined by Phase 4!).
    pub return_type: IrType,
    /// Number of captured free-variable cells expected in closure env.
    pub free_var_count: u32,
    /// Number of keyword-only parameters (placed right before `*args`/`**kwargs`).
    pub kwonly_count: u32,
    /// True if this function takes `*args`.
    pub has_vararg: bool,
    /// True if this function takes `**kwargs`.
    pub has_kwarg: bool,
    /// True if this is a monomorphically specialized clone created by Phase 4.
    pub is_specialized: bool,
    /// Original unspecialized `Dyn` twin for hardware-overflow deoptimization (Phase 12).
    pub deopt_fallback: Option<FuncId>,
    /// Top-level module global name if bound at module scope (for PEP 509 epoch watchpoints).
    pub global_name: Option<String>,
    /// True if this function is provably side-effect-free (safe for overflow-triggered re-execution).
    pub is_pure: bool,
    /// 1-based source line number of function definition (`1` for `<module>`).
    pub source_line: u32,
    /// Optional Phase 25 frame-local descriptor table (`None` for non-introspected functions).
    pub frame_layout: Option<FrameLayout>,
    /// True when inlining must preserve this function's call frame (tracing / `_getframe`).
    pub no_inline: bool,
    /// Optional PGO branch weight profile entries `(block_id, taken_count, not_taken_count)`.
    pub branch_weights: Vec<(BlockId, u64, u64)>,
    /// Local variable slot declarations.
    pub locals: Vec<LocalDecl>,
    /// Basic blocks (`blocks[0]` is always the entry block).
    pub blocks: Vec<BasicBlock>,
    /// Next available `ValueId` counter.
    pub next_value: u32,
}

impl IrFunction {
    /// Allocates a new basic block and returns its [`BlockId`].
    pub fn new_block(&mut self) -> BlockId {
        let id = BlockId(u32::try_from(self.blocks.len()).unwrap_or(u32::MAX));
        self.blocks.push(BasicBlock {
            id,
            params: Vec::new(),
            insts: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        id
    }

    /// Allocates a fresh SSA [`ValueId`] and appends it as a block parameter of `block`.
    pub fn add_block_param(&mut self, block: BlockId, ty: IrType) -> ValueId {
        let val = ValueId(self.next_value);
        self.next_value = self.next_value.saturating_add(1);
        if let Some(bb) = self.blocks.get_mut(block.index()) {
            bb.params.push((val, ty));
        }
        val
    }

    /// Declares a new local variable slot.
    pub fn new_local(
        &mut self,
        name: impl Into<String>,
        ty: IrType,
        annotated_ty: Option<IrType>,
        is_param: bool,
        is_cell: bool,
    ) -> LocalId {
        let id = LocalId(u32::try_from(self.locals.len()).unwrap_or(u32::MAX));
        self.locals.push(LocalDecl {
            id,
            name: name.into(),
            ty,
            annotated_ty,
            is_param,
            is_cell,
        });
        id
    }

    /// Appends an SSA instruction to `block` and returns its result [`ValueId`].
    pub fn emit(&mut self, block: BlockId, ty: IrType, op: IrOp) -> ValueId {
        let result = ValueId(self.next_value);
        self.next_value = self.next_value.saturating_add(1);
        if let Some(bb) = self.blocks.get_mut(block.index()) {
            bb.insts.push(IrInst { result, ty, op });
        }
        result
    }

    /// Sets the terminator of `block`.
    pub fn terminate(&mut self, block: BlockId, term: Terminator) {
        if let Some(bb) = self.blocks.get_mut(block.index()) {
            bb.terminator = term;
        }
    }

    /// Returns `true` if `block` already has a non-`Unreachable` terminator.
    #[inline]
    pub fn is_terminated(&self, block: BlockId) -> bool {
        self.blocks
            .get(block.index())
            .is_some_and(|bb| !matches!(bb.terminator, Terminator::Unreachable))
    }
}

/// Complete lowered IR module ready for Phase 4 optimization and Phase 5 Cranelift AOT codegen.
#[derive(Clone, PartialEq, Debug)]
pub struct IrModule {
    pub name: String,
    /// Source file path / display name for CPython-format tracebacks and DWARF debug info.
    pub file_name: String,
    /// Opt-in unchecked wrapping `i64` mode (`--fast-i64`); false by default (100% sound BigInt overflow deopt).
    pub fast_i64: bool,
    /// True if AST scan detected `sys.settrace` / `sys.setprofile` / `sys.monitoring`.
    pub uses_tracing: bool,
    /// True if AST scan detected `sys._getframe` / `inspect.currentframe` / `inspect.stack`.
    pub uses_frame_introspection: bool,
    /// True when compiled explicitly with `--trace` or `-g`.
    pub trace_enabled: bool,
    /// True when this module is an imported sub-module or JIT exec/import snippet (preserves all module global exports).
    pub is_sub_module: bool,
    /// Enables Tier 2+ clean backend lowering (3-state static line lattice, precise temp-frame/drain elision, dead function/thunk pruning).
    pub clean_codegen: bool,
    pub functions: Vec<IrFunction>,
    /// Entry function (`__main__` module initializer, always `FuncId(0)`).
    pub entry: FuncId,
}
