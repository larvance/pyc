//! Phase 3: Typed CFG + SSA IR (`pyc-ir`), lowering from Unified AST + SemanticModel,
//! structural SSA verifier, and textual IR pretty-printer.

pub mod coro_split;
pub mod dump;
pub mod ir;
pub mod lower;
pub mod native_stub;
pub mod verify;

pub use dump::dump_module;
pub use ir::{
    BasicBlock, BinOpKind, BlockId, CmpKind, FrameLayout, FrameLocalDesc, FuncId, IrFunction,
    IrInst, IrModule, IrOp, IrType, LocalDecl, LocalId, MathBinaryOp, MathUnaryOp, NativeTy,
    Terminator, UnaryOpKind, ValueId,
};
pub use lower::{
    lower_module, lower_module_with_options, lower_module_with_source, lower_module_with_stubs,
    lower_module_with_trace,
};
pub use native_stub::{
    NativeStub, NativeStubTable, detect_native_class_methods, detect_native_stubs,
};
pub use verify::{
    compute_backedge_loop_may_alloc, compute_dyn_liveness, compute_nonzero_floats, verify_module,
};
