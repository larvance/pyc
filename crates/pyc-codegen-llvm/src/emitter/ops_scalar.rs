//! Scalar, constant, boxing/unboxing, arithmetic, checked-i64, sum, epoch, and math/builtin
//! intrinsic instruction emission for LLVM IR.

use std::fmt::Write as _;

use pyc_ir::{CmpKind, IrInst, IrOp, IrType, MathBinaryOp, MathUnaryOp};

use crate::helpers::{format_f64_hex, llvm_ty, next_tmp};

use super::{
    InstEmitCtx, ModuleEmitter, NAN_CANONICAL_NAN, NAN_PAYLOAD_MASK, NAN_QNAN_MASK, NAN_TAG_BOOL,
    NAN_TAG_INT, NAN_TAG_MASK, NAN_VAL_FALSE, NAN_VAL_TRUE,
};

impl ModuleEmitter {
    pub(super) fn emit_inst(&mut self, inst: &IrInst, ctx: &InstEmitCtx<'_>, tmp: &mut u32) {
        let r = format!("%v{}", inst.result.0);
        match &inst.op {
            IrOp::ConstInt(_) | IrOp::ConstFloat(_) | IrOp::ConstBool(_) | IrOp::ConstNone => {
                // Substituted inline at every use site via `ctx.imm_vals`.
            }
            IrOp::ConstBigInt(dec) => {
                let (p, l) = self.intern_bytes(dec.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_const_bigint(ptr {p}, i64 {l})"
                );
            }
            IrOp::ConstStr(s) => {
                let (p, l) = self.intern_bytes(s.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_const_str(ptr {p}, i64 {l})"
                );
            }
            IrOp::ConstBytes(bs) => {
                let (p, l) = self.intern_bytes(bs);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_const_bytes(ptr {p}, i64 {l})"
                );
            }
            IrOp::ConstComplex(im) => {
                let hex = format_f64_hex(*im);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_const_complex(double {hex})"
                );
            }
            IrOp::Param(idx) => {
                if ctx.imm_vals.contains_key(&inst.result) {
                    return;
                }
                let lty = llvm_ty(inst.ty);
                match inst.ty {
                    IrType::Float64 => {
                        let _ = writeln!(
                            self.body,
                            "  {r} = fadd double %arg_{idx}, 0x0000000000000000"
                        );
                    }
                    _ => {
                        let _ = writeln!(self.body, "  {r} = add {lty} %arg_{idx}, 0");
                    }
                }
            }
            IrOp::Copy(src) => {
                if ctx.imm_vals.contains_key(&inst.result) {
                    return;
                }
                let sv = ctx.get(*src, inst.ty);
                let lty = llvm_ty(inst.ty);
                match inst.ty {
                    IrType::Float64 => {
                        let _ = writeln!(self.body, "  {r} = fadd double {sv}, 0x0000000000000000");
                    }
                    _ => {
                        let _ = writeln!(self.body, "  {r} = add {lty} {sv}, 0");
                    }
                }
            }
            IrOp::SetLine(ln) => {
                if ctx.emit_tb && ctx.all_lines_live {
                    let _ = writeln!(self.body, "  call void @pyc_rt_tb_set_line(i32 {ln})");
                } else if ctx.emit_tb
                    && ctx.emit_tb_cur_line_stores
                    && ctx.live_setlines.contains(&inst.result)
                {
                    let _ = writeln!(self.body, "  store i32 {ln}, ptr %tb_cur_line");
                }
            }

            // --- Inline NaN-Boxing / Unboxing ---
            IrOp::BoxInt(a) => {
                if ctx.imm_vals.contains_key(&inst.result) {
                    return;
                }
                let x = ctx.get(*a, IrType::Int64);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %bi_shl_{id} = shl i64 {x}, 16\n\
                     \x20 %bi_sext_{id} = ashr i64 %bi_shl_{id}, 16\n\
                     \x20 %bi_ok_{id} = icmp eq i64 %bi_sext_{id}, {x}\n\
                     \x20 br i1 %bi_ok_{id}, label %bi_fast_{id}, label %bi_slow_{id}\n\
                     bi_fast_{id}:\n\
                     \x20 %bi_pay_{id} = and i64 {x}, {NAN_PAYLOAD_MASK}\n\
                     \x20 %bi_fv_{id} = or i64 %bi_pay_{id}, {NAN_TAG_INT}\n\
                     \x20 br label %bi_done_{id}\n\
                     bi_slow_{id}:\n\
                     \x20 %bi_sv_{id} = call i64 @pyc_rt_box_int(i64 {x})\n\
                     \x20 br label %bi_done_{id}\n\
                     bi_done_{id}:\n\
                     \x20 {r} = phi i64 [ %bi_fv_{id}, %bi_fast_{id} ], [ %bi_sv_{id}, %bi_slow_{id} ]"
                );
            }
            IrOp::UnboxInt(a) => {
                let x = ctx.get(*a, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ui_m_{id} = and i64 {x}, {NAN_TAG_MASK}\n\
                     \x20 %ui_ok_{id} = icmp eq i64 %ui_m_{id}, {NAN_TAG_INT}\n\
                     \x20 br i1 %ui_ok_{id}, label %ui_fast_{id}, label %ui_slow_{id}\n\
                     ui_fast_{id}:\n\
                     \x20 %ui_shl_{id} = shl i64 {x}, 16\n\
                     \x20 %ui_fv_{id} = ashr i64 %ui_shl_{id}, 16\n\
                     \x20 br label %ui_done_{id}\n\
                     ui_slow_{id}:\n\
                     \x20 %ui_sv_{id} = call i64 @pyc_rt_unbox_int(i64 {x})\n\
                     \x20 br label %ui_done_{id}\n\
                     ui_done_{id}:\n\
                     \x20 {r} = phi i64 [ %ui_fv_{id}, %ui_fast_{id} ], [ %ui_sv_{id}, %ui_slow_{id} ]"
                );
            }
            IrOp::BoxFloat(a) => {
                if ctx.imm_vals.contains_key(&inst.result) {
                    return;
                }
                let x = ctx.get(*a, IrType::Float64);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %bf_bits_{id} = bitcast double {x} to i64\n\
                     \x20 %bf_nan_{id} = fcmp uno double {x}, {x}\n\
                     \x20 {r} = select i1 %bf_nan_{id}, i64 {NAN_CANONICAL_NAN}, i64 %bf_bits_{id}"
                );
            }
            IrOp::UnboxFloat(a) => {
                let x = ctx.get(*a, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %uf_m_{id} = and i64 {x}, {NAN_QNAN_MASK}\n\
                     \x20 %uf_ok_{id} = icmp ne i64 %uf_m_{id}, {NAN_QNAN_MASK}\n\
                     \x20 br i1 %uf_ok_{id}, label %uf_fast_{id}, label %uf_slow_{id}\n\
                     uf_fast_{id}:\n\
                     \x20 %uf_fv_{id} = bitcast i64 {x} to double\n\
                     \x20 br label %uf_done_{id}\n\
                     uf_slow_{id}:\n\
                     \x20 %uf_sv_{id} = call double @pyc_rt_unbox_float(i64 {x})\n\
                     \x20 br label %uf_done_{id}\n\
                     uf_done_{id}:\n\
                     \x20 {r} = phi double [ %uf_fv_{id}, %uf_fast_{id} ], [ %uf_sv_{id}, %uf_slow_{id} ]"
                );
            }
            IrOp::BoxBool(a) => {
                if ctx.imm_vals.contains_key(&inst.result) {
                    return;
                }
                let x = ctx.get(*a, IrType::Bool);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %bb_nz_{id} = icmp ne i8 {x}, 0\n\
                     \x20 {r} = select i1 %bb_nz_{id}, i64 {NAN_VAL_TRUE}, i64 {NAN_VAL_FALSE}"
                );
            }
            IrOp::UnboxBool(a) => {
                let x = ctx.get(*a, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ub_m_{id} = and i64 {x}, {NAN_TAG_MASK}\n\
                     \x20 %ub_ok_{id} = icmp eq i64 %ub_m_{id}, {NAN_TAG_BOOL}\n\
                     \x20 br i1 %ub_ok_{id}, label %ub_fast_{id}, label %ub_slow_{id}\n\
                     ub_fast_{id}:\n\
                     \x20 %ub_b_{id} = and i64 {x}, 1\n\
                     \x20 %ub_fv_{id} = trunc i64 %ub_b_{id} to i8\n\
                     \x20 br label %ub_done_{id}\n\
                     ub_slow_{id}:\n\
                     \x20 %ub_sv_{id} = call i8 @pyc_rt_unbox_bool(i64 {x})\n\
                     \x20 br label %ub_done_{id}\n\
                     ub_done_{id}:\n\
                     \x20 {r} = phi i8 [ %ub_fv_{id}, %ub_fast_{id} ], [ %ub_sv_{id}, %ub_slow_{id} ]"
                );
            }
            IrOp::IntToFloat(a) => {
                let x = ctx.get(*a, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = sitofp i64 {x} to double");
            }

            // --- Native Unboxed Scalar Arithmetic ---
            IrOp::IntAdd(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                if ctx.need_deopt {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %oa_{id} = call {{ i64, i1 }} @llvm.sadd.with.overflow.i64(i64 {x}, i64 {y})\n\
                         \x20 {r} = extractvalue {{ i64, i1 }} %oa_{id}, 0\n\
                         \x20 %of_{id} = extractvalue {{ i64, i1 }} %oa_{id}, 1\n\
                         \x20 br i1 %of_{id}, label %deopt_bb, label %ok_{id}\n\
                         ok_{id}:"
                    );
                } else {
                    let _ = writeln!(self.body, "  {r} = add i64 {x}, {y}");
                }
            }
            IrOp::IntSub(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                if ctx.need_deopt {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %os_{id} = call {{ i64, i1 }} @llvm.ssub.with.overflow.i64(i64 {x}, i64 {y})\n\
                         \x20 {r} = extractvalue {{ i64, i1 }} %os_{id}, 0\n\
                         \x20 %of_{id} = extractvalue {{ i64, i1 }} %os_{id}, 1\n\
                         \x20 br i1 %of_{id}, label %deopt_bb, label %ok_{id}\n\
                         ok_{id}:"
                    );
                } else {
                    let _ = writeln!(self.body, "  {r} = sub i64 {x}, {y}");
                }
            }
            IrOp::IntMul(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                if ctx.need_deopt {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %om_{id} = call {{ i64, i1 }} @llvm.smul.with.overflow.i64(i64 {x}, i64 {y})\n\
                         \x20 {r} = extractvalue {{ i64, i1 }} %om_{id}, 0\n\
                         \x20 %of_{id} = extractvalue {{ i64, i1 }} %om_{id}, 1\n\
                         \x20 br i1 %of_{id}, label %deopt_bb, label %ok_{id}\n\
                         ok_{id}:"
                    );
                } else {
                    let _ = writeln!(self.body, "  {r} = mul i64 {x}, {y}");
                }
            }
            IrOp::IntFloorDiv(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_int_floordiv(i64 {x}, i64 {y})"
                );
            }
            IrOp::IntMod(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_int_mod(i64 {x}, i64 {y})"
                );
            }
            IrOp::IntBitAnd(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                let _ = writeln!(self.body, "  {r} = and i64 {x}, {y}");
            }
            IrOp::IntBitOr(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                let _ = writeln!(self.body, "  {r} = or i64 {x}, {y}");
            }
            IrOp::IntBitXor(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                let _ = writeln!(self.body, "  {r} = xor i64 {x}, {y}");
            }
            IrOp::IntShl(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                let _ = writeln!(self.body, "  {r} = shl i64 {x}, {y}");
            }
            IrOp::IntShr(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                let _ = writeln!(self.body, "  {r} = ashr i64 {x}, {y}");
            }
            IrOp::IntNeg(a) => {
                let x = ctx.get(*a, IrType::Int64);
                if ctx.need_deopt {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %on_{id} = icmp eq i64 {x}, -9223372036854775808\n\
                         \x20 br i1 %on_{id}, label %deopt_bb, label %ok_{id}\n\
                         ok_{id}:\n\
                         \x20 {r} = sub i64 0, {x}"
                    );
                } else {
                    let _ = writeln!(self.body, "  {r} = sub i64 0, {x}");
                }
            }
            IrOp::IntInvert(a) => {
                let x = ctx.get(*a, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = xor i64 {x}, -1");
            }
            IrOp::IntCmp(kind, a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                let cc = match kind {
                    CmpKind::Eq => "eq",
                    CmpKind::NotEq => "ne",
                    CmpKind::Lt => "slt",
                    CmpKind::LtE => "sle",
                    CmpKind::Gt => "sgt",
                    CmpKind::GtE => "sge",
                    _ => "eq",
                };
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ic_{id} = icmp {cc} i64 {x}, {y}\n  {r} = zext i1 %ic_{id} to i8"
                );
            }
            IrOp::FloatAdd(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Float64), ctx.get(*b, IrType::Float64));
                let _ = writeln!(self.body, "  {r} = fadd double {x}, {y}");
            }
            IrOp::FloatSub(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Float64), ctx.get(*b, IrType::Float64));
                let _ = writeln!(self.body, "  {r} = fsub double {x}, {y}");
            }
            IrOp::FloatMul(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Float64), ctx.get(*b, IrType::Float64));
                let _ = writeln!(self.body, "  {r} = fmul double {x}, {y}");
            }
            IrOp::FloatDiv(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Float64), ctx.get(*b, IrType::Float64));
                if ctx.nonzero_floats.contains(b) {
                    let _ = writeln!(self.body, "  {r} = fdiv double {x}, {y}");
                } else {
                    let id = next_tmp(tmp);
                    let _ = writeln!(
                        self.body,
                        "  %fdz_{id} = fcmp oeq double {y}, 0x0000000000000000\n\
                         \x20 br i1 %fdz_{id}, label %fd_err_{id}, label %fd_ok_{id}\n\
                         fd_ok_{id}:\n\
                         \x20 %fdv_{id} = fdiv double {x}, {y}\n\
                         \x20 br label %fd_done_{id}\n\
                         fd_err_{id}:\n\
                         \x20 %fde_{id} = call double @pyc_rt_float_div(double {x}, double {y})\n\
                         \x20 br label %fd_done_{id}\n\
                         fd_done_{id}:\n\
                         \x20 {r} = phi double [ %fdv_{id}, %fd_ok_{id} ], [ %fde_{id}, %fd_err_{id} ]"
                    );
                }
            }
            IrOp::FloatNeg(a) => {
                let x = ctx.get(*a, IrType::Float64);
                let _ = writeln!(self.body, "  {r} = fneg double {x}");
            }
            IrOp::FloatSqrt(a) => {
                let x = ctx.get(*a, IrType::Float64);
                let _ = writeln!(self.body, "  {r} = call double @llvm.sqrt.f64(double {x})");
            }
            IrOp::FloatToInt(a) => {
                let x = ctx.get(*a, IrType::Float64);
                let _ = writeln!(self.body, "  {r} = fptosi double {x} to i64");
            }
            IrOp::FloatUnaryMath(op, a) => {
                let x = ctx.get(*a, IrType::Float64);
                let sym = match op {
                    MathUnaryOp::Sin => "@llvm.sin.f64",
                    MathUnaryOp::Cos => "@llvm.cos.f64",
                    MathUnaryOp::Tan => "@pyc_rt_libm_tan",
                    MathUnaryOp::Exp => "@llvm.exp.f64",
                    MathUnaryOp::Log => "@llvm.log.f64",
                    MathUnaryOp::Floor => "@llvm.floor.f64",
                    MathUnaryOp::Ceil => "@llvm.ceil.f64",
                    MathUnaryOp::Fabs => "@llvm.fabs.f64",
                };
                let _ = writeln!(self.body, "  {r} = call double {sym}(double {x})");
            }
            IrOp::FloatBinaryMath(op, a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Float64), ctx.get(*b, IrType::Float64));
                let sym = match op {
                    MathBinaryOp::Hypot => "@pyc_rt_libm_hypot",
                    MathBinaryOp::Pow => "@llvm.pow.f64",
                };
                let _ = writeln!(
                    self.body,
                    "  {r} = call double {sym}(double {x}, double {y})"
                );
            }
            IrOp::FloatFma(a, b, c) => {
                let (x, y, z) = (
                    ctx.get(*a, IrType::Float64),
                    ctx.get(*b, IrType::Float64),
                    ctx.get(*c, IrType::Float64),
                );
                let _ = writeln!(
                    self.body,
                    "  {r} = call double @llvm.fma.f64(double {x}, double {y}, double {z})"
                );
            }
            IrOp::FloatCmp(kind, a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Float64), ctx.get(*b, IrType::Float64));
                let cc = match kind {
                    CmpKind::Eq => "oeq",
                    CmpKind::NotEq => "une",
                    CmpKind::Lt => "olt",
                    CmpKind::LtE => "ole",
                    CmpKind::Gt => "ogt",
                    CmpKind::GtE => "oge",
                    _ => "oeq",
                };
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %fc_{id} = fcmp {cc} double {x}, {y}\n  {r} = zext i1 %fc_{id} to i8"
                );
            }
            IrOp::BoolNot(a) => {
                let x = ctx.get(*a, IrType::Bool);
                let _ = writeln!(self.body, "  {r} = xor i8 {x}, 1");
            }
            IrOp::FastLen(a) => {
                let x = ctx.get(*a, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_fast_len(i64 {x})");
            }
            IrOp::FastOrd(a) => {
                let x = ctx.get(*a, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_fast_ord(i64 {x})");
            }
            IrOp::FastChr(a) => {
                let x = ctx.get(*a, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_fast_chr(i64 {x})");
            }
            IrOp::IsInstanceBuiltin(a, tag) => {
                let x = ctx.get(*a, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_isinstance_builtin(i64 {x}, i8 {tag})"
                );
            }
            IrOp::TryListAppend(list, item) => {
                let (l, v) = (ctx.get(*list, IrType::Dyn), ctx.get(*item, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i8 @pyc_rt_try_list_append(i64 {l}, i64 {v})"
                );
            }

            // --- Checked i64, Sum, Epochs ---
            IrOp::CheckedIntAdd(a, b) | IrOp::CheckedIntSub(a, b) | IrOp::CheckedIntMul(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Int64), ctx.get(*b, IrType::Int64));
                let (intr, big_fn) = match inst.op {
                    IrOp::CheckedIntAdd(_, _) => ("sadd", "pyc_rt_i64_add_bigint"),
                    IrOp::CheckedIntSub(_, _) => ("ssub", "pyc_rt_i64_sub_bigint"),
                    _ => ("smul", "pyc_rt_i64_mul_bigint"),
                };
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ci_t_{id} = call {{ i64, i1 }} @llvm.{intr}.with.overflow.i64(i64 {x}, i64 {y})\n\
                     \x20 %ci_v_{id} = extractvalue {{ i64, i1 }} %ci_t_{id}, 0\n\
                     \x20 %ci_o_{id} = extractvalue {{ i64, i1 }} %ci_t_{id}, 1\n\
                     \x20 br i1 %ci_o_{id}, label %ci_ovf_{id}, label %ci_ok_{id}\n\
                     ci_ok_{id}:\n\
                     \x20 %ci_shl_{id} = shl i64 %ci_v_{id}, 16\n\
                     \x20 %ci_sext_{id} = ashr i64 %ci_shl_{id}, 16\n\
                     \x20 %ci_fit_{id} = icmp eq i64 %ci_sext_{id}, %ci_v_{id}\n\
                     \x20 br i1 %ci_fit_{id}, label %ci_inl_{id}, label %ci_box_{id}\n\
                     ci_inl_{id}:\n\
                     \x20 %ci_pay_{id} = and i64 %ci_v_{id}, {NAN_PAYLOAD_MASK}\n\
                     \x20 %ci_iv_{id} = or i64 %ci_pay_{id}, {NAN_TAG_INT}\n\
                     \x20 br label %ci_done_{id}\n\
                     ci_box_{id}:\n\
                     \x20 %ci_bv_{id} = call i64 @pyc_rt_box_int(i64 %ci_v_{id})\n\
                     \x20 br label %ci_done_{id}\n\
                     ci_ovf_{id}:\n\
                     \x20 %ci_bg_{id} = call i64 @{big_fn}(i64 {x}, i64 {y})\n\
                     \x20 br label %ci_done_{id}\n\
                     ci_done_{id}:\n\
                     \x20 {r} = phi i64 [ %ci_iv_{id}, %ci_inl_{id} ], [ %ci_bv_{id}, %ci_box_{id} ], [ %ci_bg_{id}, %ci_ovf_{id} ]"
                );
            }
            IrOp::SumInit => {
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_sum_init()");
            }
            IrOp::SumAddI64(acc, val) => {
                let (a, v) = (ctx.get(*acc, IrType::Int64), ctx.get(*val, IrType::Int64));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_sum_add_i64(i64 {a}, i64 {v})"
                );
            }
            IrOp::SumAddDyn(acc, val) => {
                let (a, v) = (ctx.get(*acc, IrType::Int64), ctx.get(*val, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_sum_add_dyn(i64 {a}, i64 {v})"
                );
            }
            IrOp::SumFinish(acc) => {
                let a = ctx.get(*acc, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_sum_finish(i64 {a})");
            }
            IrOp::CheckGlobalEpoch => {
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ge_{id} = call i64 @pyc_rt_global_fn_epoch()\n\
                     \x20 %ge_c_{id} = icmp eq i64 %ge_{id}, 0\n\
                     \x20 {r} = zext i1 %ge_c_{id} to i8"
                );
            }
            IrOp::CheckTypeEpoch => {
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %te_{id} = call i64 @pyc_rt_type_epoch()\n\
                     \x20 %te_c_{id} = icmp eq i64 %te_{id}, 0\n\
                     \x20 {r} = zext i1 %te_c_{id} to i8"
                );
            }

            // Dispatch remaining categories to specialized emitter submodules.
            IrOp::DynBinOp(_, _, _)
            | IrOp::DynInplaceBinOp(_, _, _)
            | IrOp::DynUnaryOp(_, _)
            | IrOp::DynCmp(_, _, _)
            | IrOp::DynTruthy(_)
            | IrOp::LoadLocal(_)
            | IrOp::StoreLocal(_, _)
            | IrOp::LoadGlobal(_)
            | IrOp::StoreGlobal(_, _)
            | IrOp::DelGlobal(_)
            | IrOp::ImportModule(_)
            | IrOp::ImportFromAttr(_, _)
            | IrOp::ImportStar(_)
            | IrOp::MakeCell(_)
            | IrOp::LoadCell(_)
            | IrOp::StoreCell(_, _)
            | IrOp::LoadClosureEnv(_)
            | IrOp::MakeFunc { .. }
            | IrOp::CallDirect { .. }
            | IrOp::CallDyn { .. }
            | IrOp::CallDynEx { .. }
            | IrOp::CallMethod { .. }
            | IrOp::PicMethodId { .. }
            | IrOp::PicPreload(_)
            | IrOp::CallNative { .. } => self.emit_op_vars_calls(inst, &r, ctx, tmp),

            IrOp::PinBuffer { .. }
            | IrOp::BufLoadBool(_, _)
            | IrOp::BufLoadI64(_, _)
            | IrOp::BufLoadF64(_, _)
            | IrOp::BufLoadU8(_, _)
            | IrOp::BufLoadI32(_, _)
            | IrOp::BufLoadF32(_, _)
            | IrOp::BufStoreBool(_, _, _)
            | IrOp::BufStoreI64(_, _, _)
            | IrOp::BufStoreF64(_, _, _)
            | IrOp::BufStoreU8(_, _, _)
            | IrOp::BufStoreI32(_, _, _)
            | IrOp::BufStoreF32(_, _, _)
            | IrOp::IsInt(_)
            | IrOp::IsFloat(_)
            | IrOp::IsBool(_)
            | IrOp::ValEqBits(_, _)
            | IrOp::PgoInit(_)
            | IrOp::PgoRecordParam { .. }
            | IrOp::PgoRecordBranch { .. }
            | IrOp::PgoRecordCall { .. }
            | IrOp::BufAllocF64(_)
            | IrOp::BufAllocI64(_)
            | IrOp::FusedDotF64(_, _)
            | IrOp::FusedBufEval { .. }
            | IrOp::FusedBufReduce { .. }
            | IrOp::FusedBufWhere { .. } => self.emit_op_buffer(inst, &r, ctx, tmp),

            _ => self.emit_op_containers(inst, &r, ctx, tmp),
        }
    }
}
