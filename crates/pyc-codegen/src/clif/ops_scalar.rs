//! Scalar, constant, boxing/unboxing, arithmetic, checked-i64, sum, epoch, and math/builtin
//! intrinsic Cranelift instruction emission.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Type, Value, types};
use cranelift_frontend::{FunctionBuilder, Variable};
use cranelift_module::{FuncId as ClifFuncId, Module};
use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{
    CmpKind, FuncId, IrFunction, IrModule, IrOp, IrType, MathBinaryOp, MathUnaryOp, ValueId,
};
use pyc_rt::PyVal;

use super::driver::default_clif_val;
use super::ops_buffer::emit_op_buffer;
use super::ops_containers::emit_op_containers;
use super::ops_vars_calls::emit_op_vars_calls;
use super::runtime_sigs::RuntimeSymbols;
use super::{DataPool, clif_bytes_ptr_len, clif_call_rt, clif_get};

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_inst<M: Module>(
    op: &IrOp,
    result_ty: IrType,
    ir_fn: &IrFunction,
    deopt_bb: Option<cranelift_codegen::ir::Block>,
    fn_params: &[Value],
    local_vars: &[Variable],
    val_map: &FxHashMap<ValueId, Value>,
    val_types: &FxHashMap<ValueId, IrType>,
    nonzero_floats: &FxHashSet<ValueId>,
    ir_module: &IrModule,
    fn_ids: &[ClifFuncId],
    inner_fn_ids: &FxHashMap<FuncId, ClifFuncId>,
    func_id_offset: u32,
    rt: &RuntimeSymbols,
    ptr_ty: Type,
    data_pool: &mut DataPool,
    obj_module: &mut M,
    func_refs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
    pic_preload_slot: Option<cranelift_codegen::ir::StackSlot>,
    builder: &mut FunctionBuilder<'_>,
) -> Result<Value, String> {
    let get =
        |id: ValueId, b: &mut FunctionBuilder<'_>| -> Value { clif_get(id, val_map, val_types, b) };
    let call_rt = |fid: ClifFuncId,
                   args: &[Value],
                   obj_mod: &mut M,
                   frefs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                   b: &mut FunctionBuilder<'_>|
     -> Value { clif_call_rt(fid, args, obj_mod, frefs, b) };
    let get_bytes_ptr_len = |bytes: &[u8],
                             pool: &mut DataPool,
                             obj_mod: &mut M,
                             b: &mut FunctionBuilder<'_>|
     -> Result<(Value, Value), String> {
        clif_bytes_ptr_len(bytes, ptr_ty, pool, obj_mod, b)
    };

    let out = match op {
        IrOp::ConstInt(n) => builder.ins().iconst(types::I64, *n),
        IrOp::ConstFloat(f) => builder.ins().f64const(*f),
        IrOp::ConstBool(b) => builder.ins().iconst(types::I8, i64::from(*b)),
        IrOp::ConstNone => builder
            .ins()
            .iconst(types::I64, PyVal::NONE.to_bits() as i64),
        IrOp::ConstBigInt(s) => {
            let (p, l) = get_bytes_ptr_len(s.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.const_bigint, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::ConstStr(s) => {
            let (p, l) = get_bytes_ptr_len(s.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.const_str, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::ConstBytes(bs) => {
            let (p, l) = get_bytes_ptr_len(bs, data_pool, obj_module, builder)?;
            call_rt(rt.const_bytes, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::ConstComplex(im) => {
            let v = builder.ins().f64const(*im);
            call_rt(rt.const_complex, &[v], obj_module, func_refs, builder)
        }

        IrOp::Param(idx) => fn_params
            .get(*idx as usize)
            .copied()
            .unwrap_or_else(|| default_clif_val(result_ty, builder)),
        IrOp::Copy(v) => get(*v, builder),

        IrOp::BoxInt(v) => {
            let a = get(*v, builder);
            // Fast 48-bit inline NaN-boxed integer: `(a << 16) >> 16 == a`.
            let shl = builder.ins().ishl_imm_u(a, 16);
            let sext = builder.ins().sshr_imm_u(shl, 16);
            let fits = builder.ins().icmp(IntCC::Equal, sext, a);
            let fast_bb = builder.create_block();
            let slow_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::I64);
            builder.ins().brif(fits, fast_bb, &[], slow_bb, &[]);

            builder.switch_to_block(fast_bb);
            let payload_mask = builder.ins().iconst(types::I64, 0x0000_FFFF_FFFF_FFFF_i64);
            let payload = builder.ins().band(a, payload_mask);
            let tag = builder
                .ins()
                .iconst(types::I64, (0xFFFA_0000_0000_0000_u64) as i64);
            let boxed = builder.ins().bor(payload, tag);
            builder.ins().jump(merge_bb, &[boxed.into()]);

            builder.switch_to_block(slow_bb);
            let slow_v = call_rt(rt.box_int, &[a], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[slow_v.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::UnboxInt(v) => {
            let a = get(*v, builder);
            let mask = builder
                .ins()
                .iconst(types::I64, (0xFFFF_0000_0000_0000_u64) as i64);
            let masked = builder.ins().band(a, mask);
            let int_tag = builder
                .ins()
                .iconst(types::I64, (0xFFFA_0000_0000_0000_u64) as i64);
            let is_inline = builder.ins().icmp(IntCC::Equal, masked, int_tag);
            let fast_bb = builder.create_block();
            let slow_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::I64);
            builder.ins().brif(is_inline, fast_bb, &[], slow_bb, &[]);

            builder.switch_to_block(fast_bb);
            let shl = builder.ins().ishl_imm_u(a, 16);
            let unboxed = builder.ins().sshr_imm_u(shl, 16);
            builder.ins().jump(merge_bb, &[unboxed.into()]);

            builder.switch_to_block(slow_bb);
            let slow_v = call_rt(rt.unbox_int, &[a], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[slow_v.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::BoxFloat(v) => {
            let a = get(*v, builder);
            let is_nan = builder.ins().fcmp(FloatCC::Unordered, a, a);
            let bits = builder.ins().bitcast(types::I64, MemFlagsData::new(), a);
            let canon_nan = builder.ins().iconst(types::I64, 0x7FF8_0000_0000_0000_i64);
            builder.ins().select(is_nan, canon_nan, bits)
        }
        IrOp::UnboxFloat(v) => {
            let a = get(*v, builder);
            let qnan = builder
                .ins()
                .iconst(types::I64, (0xFFF8_0000_0000_0000_u64) as i64);
            let masked = builder.ins().band(a, qnan);
            let is_f = builder.ins().icmp(IntCC::NotEqual, masked, qnan);
            let fast_bb = builder.create_block();
            let slow_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::F64);
            builder.ins().brif(is_f, fast_bb, &[], slow_bb, &[]);

            builder.switch_to_block(fast_bb);
            let fv = builder.ins().bitcast(types::F64, MemFlagsData::new(), a);
            builder.ins().jump(merge_bb, &[fv.into()]);

            builder.switch_to_block(slow_bb);
            let slow_v = call_rt(rt.unbox_float, &[a], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[slow_v.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::BoxBool(v) => {
            let a = get(*v, builder);
            let tv = builder
                .ins()
                .iconst(types::I64, PyVal::TRUE.to_bits() as i64);
            let fv = builder
                .ins()
                .iconst(types::I64, PyVal::FALSE.to_bits() as i64);
            builder.ins().select(a, tv, fv)
        }
        IrOp::UnboxBool(v) => {
            let a = get(*v, builder);
            let mask = builder
                .ins()
                .iconst(types::I64, (0xFFFF_FFFF_FFFF_FFFE_u64) as i64);
            let masked = builder.ins().band(a, mask);
            let false_bits = builder
                .ins()
                .iconst(types::I64, PyVal::FALSE.to_bits() as i64);
            let is_bool = builder.ins().icmp(IntCC::Equal, masked, false_bits);
            let fast_bb = builder.create_block();
            let slow_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::I8);
            builder.ins().brif(is_bool, fast_bb, &[], slow_bb, &[]);

            builder.switch_to_block(fast_bb);
            let bit = builder.ins().band_imm_u(a, 1);
            let b8 = builder.ins().ireduce(types::I8, bit);
            builder.ins().jump(merge_bb, &[b8.into()]);

            builder.switch_to_block(slow_bb);
            let slow_v = call_rt(rt.unbox_bool, &[a], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[slow_v.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::IntToFloat(v) => {
            let a = get(*v, builder);
            builder.ins().fcvt_from_sint(types::F64, a)
        }

        // --- Unboxed native scalar instructions (hardware overflow-checked -> cold deopt!) ---
        IrOp::IntAdd(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            if let Some(dbb) = deopt_bb {
                let (res, ovf) = builder.ins().sadd_overflow(x, y);
                let ok_bb = builder.create_block();
                builder.ins().brif(ovf, dbb, &[], ok_bb, &[]);
                builder.switch_to_block(ok_bb);
                res
            } else {
                builder.ins().iadd(x, y)
            }
        }
        IrOp::IntSub(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            if let Some(dbb) = deopt_bb {
                let (res, ovf) = builder.ins().ssub_overflow(x, y);
                let ok_bb = builder.create_block();
                builder.ins().brif(ovf, dbb, &[], ok_bb, &[]);
                builder.switch_to_block(ok_bb);
                res
            } else {
                builder.ins().isub(x, y)
            }
        }
        IrOp::IntMul(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            if let Some(dbb) = deopt_bb {
                let (res, ovf) = builder.ins().smul_overflow(x, y);
                let ok_bb = builder.create_block();
                builder.ins().brif(ovf, dbb, &[], ok_bb, &[]);
                builder.switch_to_block(ok_bb);
                res
            } else {
                builder.ins().imul(x, y)
            }
        }
        IrOp::IntFloorDiv(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(rt.int_floordiv, &[x, y], obj_module, func_refs, builder)
        }
        IrOp::IntMod(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(rt.int_mod, &[x, y], obj_module, func_refs, builder)
        }
        IrOp::IntBitAnd(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().band(x, y)
        }
        IrOp::IntBitOr(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().bor(x, y)
        }
        IrOp::IntBitXor(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().bxor(x, y)
        }
        IrOp::IntShl(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().ishl(x, y)
        }
        IrOp::IntShr(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().sshr(x, y)
        }
        IrOp::IntNeg(a) => {
            let x = get(*a, builder);
            if let Some(dbb) = deopt_bb {
                let is_min = builder.ins().icmp_imm_s(IntCC::Equal, x, i64::MIN);
                let ok_bb = builder.create_block();
                builder.ins().brif(is_min, dbb, &[], ok_bb, &[]);
                builder.switch_to_block(ok_bb);
            }
            builder.ins().ineg(x)
        }
        IrOp::IntInvert(a) => {
            let x = get(*a, builder);
            builder.ins().bnot(x)
        }
        IrOp::IntCmp(kind, a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            let cc = match kind {
                CmpKind::Eq => IntCC::Equal,
                CmpKind::NotEq => IntCC::NotEqual,
                CmpKind::Lt => IntCC::SignedLessThan,
                CmpKind::LtE => IntCC::SignedLessThanOrEqual,
                CmpKind::Gt => IntCC::SignedGreaterThan,
                CmpKind::GtE => IntCC::SignedGreaterThanOrEqual,
                _ => IntCC::Equal,
            };
            builder.ins().icmp(cc, x, y)
        }

        IrOp::FloatAdd(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().fadd(x, y)
        }
        IrOp::FloatSub(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().fsub(x, y)
        }
        IrOp::FloatMul(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().fmul(x, y)
        }
        IrOp::FloatDiv(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            if nonzero_floats.contains(b) {
                builder.ins().fdiv(x, y)
            } else {
                // Fast-path native `fdiv` when `y != 0.0`; cold path calls `pyc_rt_float_div` to raise ZeroDivisionError!
                let zero = builder.ins().f64const(0.0);
                let is_zero = builder.ins().fcmp(FloatCC::Equal, y, zero);
                let err_bb = builder.create_block();
                let ok_bb = builder.create_block();
                let merge_bb = builder.create_block();
                builder.append_block_param(merge_bb, types::F64);
                builder.ins().brif(is_zero, err_bb, &[], ok_bb, &[]);

                builder.switch_to_block(err_bb);
                let err_v = call_rt(rt.float_div, &[x, y], obj_module, func_refs, builder);
                builder.ins().jump(merge_bb, &[err_v.into()]);

                builder.switch_to_block(ok_bb);
                let div_v = builder.ins().fdiv(x, y);
                builder.ins().jump(merge_bb, &[div_v.into()]);

                builder.switch_to_block(merge_bb);
                builder.block_params(merge_bb)[0]
            }
        }
        IrOp::FloatNeg(a) => {
            let x = get(*a, builder);
            builder.ins().fneg(x)
        }
        IrOp::FloatSqrt(a) => {
            let x = get(*a, builder);
            builder.ins().sqrt(x)
        }
        IrOp::FloatToInt(a) => {
            let x = get(*a, builder);
            builder.ins().fcvt_to_sint(types::I64, x)
        }
        IrOp::FloatUnaryMath(op, a) => {
            let x = get(*a, builder);
            match op {
                MathUnaryOp::Fabs => builder.ins().fabs(x),
                MathUnaryOp::Floor => builder.ins().floor(x),
                MathUnaryOp::Ceil => builder.ins().ceil(x),
                MathUnaryOp::Sin => call_rt(rt.libm_sin, &[x], obj_module, func_refs, builder),
                MathUnaryOp::Cos => call_rt(rt.libm_cos, &[x], obj_module, func_refs, builder),
                MathUnaryOp::Tan => call_rt(rt.libm_tan, &[x], obj_module, func_refs, builder),
                MathUnaryOp::Exp => call_rt(rt.libm_exp, &[x], obj_module, func_refs, builder),
                MathUnaryOp::Log => call_rt(rt.libm_log, &[x], obj_module, func_refs, builder),
            }
        }
        IrOp::FloatBinaryMath(op, a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            let callee = match op {
                MathBinaryOp::Hypot => rt.libm_hypot,
                MathBinaryOp::Pow => rt.libm_pow,
            };
            call_rt(callee, &[x, y], obj_module, func_refs, builder)
        }
        IrOp::FloatFma(a, b, c) => {
            let (x, y, z) = (get(*a, builder), get(*b, builder), get(*c, builder));
            call_rt(rt.libm_fma, &[x, y, z], obj_module, func_refs, builder)
        }
        IrOp::FastLen(a) => {
            let x = get(*a, builder);
            call_rt(rt.fast_len, &[x], obj_module, func_refs, builder)
        }
        IrOp::FastOrd(a) => {
            let x = get(*a, builder);
            call_rt(rt.fast_ord, &[x], obj_module, func_refs, builder)
        }
        IrOp::FastChr(a) => {
            let x = get(*a, builder);
            call_rt(rt.fast_chr, &[x], obj_module, func_refs, builder)
        }
        IrOp::IsInstanceBuiltin(a, tag) => {
            let x = get(*a, builder);
            let t = builder.ins().iconst(types::I8, i64::from(*tag));
            call_rt(
                rt.isinstance_builtin,
                &[x, t],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::TryListAppend(list, item) => {
            let (l, v) = (get(*list, builder), get(*item, builder));
            call_rt(rt.try_list_append, &[l, v], obj_module, func_refs, builder)
        }
        IrOp::FloatCmp(kind, a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            let cc = match kind {
                CmpKind::Eq => FloatCC::Equal,
                CmpKind::NotEq => FloatCC::NotEqual,
                CmpKind::Lt => FloatCC::LessThan,
                CmpKind::LtE => FloatCC::LessThanOrEqual,
                CmpKind::Gt => FloatCC::GreaterThan,
                CmpKind::GtE => FloatCC::GreaterThanOrEqual,
                _ => FloatCC::Equal,
            };
            builder.ins().fcmp(cc, x, y)
        }
        IrOp::BoolNot(a) => {
            let x = get(*a, builder);
            builder.ins().bxor_imm_u(x, 1)
        }

        IrOp::SetLine(line) => {
            let emit_line = !ir_fn.is_specialized
                || ir_module.uses_tracing
                || ir_module.trace_enabled
                || ir_module.uses_frame_introspection
                || ir_fn.frame_layout.is_some()
                || ir_fn.blocks.iter().any(|bb| {
                    bb.insts.iter().any(|inst| {
                        matches!(
                            inst.op,
                            IrOp::Raise(_)
                                | IrOp::RaiseFrom(_, _)
                                | IrOp::AssertFail(_)
                                | IrOp::CheckExc
                        )
                    })
                });
            if emit_line {
                let ln = builder.ins().iconst(types::I32, i64::from(*line));
                call_rt(rt.tb_set_line, &[ln], obj_module, func_refs, builder)
            } else {
                builder
                    .ins()
                    .iconst(types::I64, PyVal::NONE.to_bits() as i64)
            }
        }
        IrOp::CheckedIntAdd(a, b) | IrOp::CheckedIntSub(a, b) | IrOp::CheckedIntMul(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            let ((res, ovf), big_fn) = match op {
                IrOp::CheckedIntAdd(_, _) => (builder.ins().sadd_overflow(x, y), rt.i64_add_bigint),
                IrOp::CheckedIntSub(_, _) => (builder.ins().ssub_overflow(x, y), rt.i64_sub_bigint),
                _ => (builder.ins().smul_overflow(x, y), rt.i64_mul_bigint),
            };
            let ok_bb = builder.create_block();
            let ovf_bb = builder.create_block();
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, types::I64);
            builder.ins().brif(ovf, ovf_bb, &[], ok_bb, &[]);

            builder.switch_to_block(ok_bb);
            let shl = builder.ins().ishl_imm_u(res, 16);
            let sext = builder.ins().sshr_imm_u(shl, 16);
            let fits48 = builder.ins().icmp(IntCC::Equal, sext, res);
            let box_fast = builder.create_block();
            let box_slow = builder.create_block();
            builder.ins().brif(fits48, box_fast, &[], box_slow, &[]);

            builder.switch_to_block(box_fast);
            let payload_mask = builder.ins().iconst(types::I64, 0x0000_FFFF_FFFF_FFFF_i64);
            let payload = builder.ins().band(res, payload_mask);
            let tag = builder
                .ins()
                .iconst(types::I64, (0xFFFA_0000_0000_0000_u64) as i64);
            let boxed_inline = builder.ins().bor(payload, tag);
            builder.ins().jump(merge_bb, &[boxed_inline.into()]);

            builder.switch_to_block(box_slow);
            let boxed_slow = call_rt(rt.box_int, &[res], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[boxed_slow.into()]);

            builder.switch_to_block(ovf_bb);
            let big = call_rt(big_fn, &[x, y], obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[big.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        IrOp::SumInit => call_rt(rt.sum_init, &[], obj_module, func_refs, builder),
        IrOp::SumAddI64(acc, val) => {
            let (a, v) = (get(*acc, builder), get(*val, builder));
            call_rt(rt.sum_add_i64, &[a, v], obj_module, func_refs, builder)
        }
        IrOp::SumAddDyn(acc, val) => {
            let (a, v) = (get(*acc, builder), get(*val, builder));
            call_rt(rt.sum_add_dyn, &[a, v], obj_module, func_refs, builder)
        }
        IrOp::SumFinish(acc) => {
            let a = get(*acc, builder);
            call_rt(rt.sum_finish, &[a], obj_module, func_refs, builder)
        }
        IrOp::CheckGlobalEpoch => {
            let ep = call_rt(rt.global_fn_epoch, &[], obj_module, func_refs, builder);
            builder.ins().icmp_imm_s(IntCC::Equal, ep, 0)
        }
        IrOp::CheckTypeEpoch => {
            let ep = call_rt(rt.type_epoch, &[], obj_module, func_refs, builder);
            builder.ins().icmp_imm_s(IntCC::Equal, ep, 0)
        }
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
        | IrOp::CallNative { .. } => {
            return emit_op_vars_calls(
                op,
                result_ty,
                ir_fn,
                deopt_bb,
                fn_params,
                local_vars,
                val_map,
                val_types,
                nonzero_floats,
                ir_module,
                fn_ids,
                inner_fn_ids,
                func_id_offset,
                rt,
                ptr_ty,
                data_pool,
                obj_module,
                func_refs,
                pic_preload_slot,
                builder,
            );
        }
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
        | IrOp::FusedBufWhere { .. } => {
            return emit_op_buffer(
                op, local_vars, val_map, val_types, rt, ptr_ty, data_pool, obj_module, func_refs,
                builder,
            );
        }
        _ => {
            return emit_op_containers(
                op,
                val_map,
                val_types,
                func_id_offset,
                rt,
                ptr_ty,
                data_pool,
                obj_module,
                func_refs,
                builder,
            );
        }
    };
    Ok(out)
}
