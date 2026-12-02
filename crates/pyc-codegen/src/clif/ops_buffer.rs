//! Pinned buffer loads/stores, inline tag guards, PGO probes, and fused array buffer kernels.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    InstBuilder, MemFlagsData, StackSlotData, StackSlotKind, Type, Value, types,
};
use cranelift_frontend::{FunctionBuilder, Variable};
use cranelift_module::{FuncId as ClifFuncId, Module};
use rustc_hash::FxHashMap;

use pyc_ir::{IrOp, IrType, ValueId};
use pyc_rt::PyVal;

use super::runtime_sigs::RuntimeSymbols;
use super::{DataPool, clif_bytes_ptr_len, clif_call_rt, clif_get};

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_op_buffer<M: Module>(
    op: &IrOp,
    local_vars: &[Variable],
    val_map: &FxHashMap<ValueId, Value>,
    val_types: &FxHashMap<ValueId, IrType>,
    rt: &RuntimeSymbols,
    ptr_ty: Type,
    data_pool: &mut DataPool,
    obj_module: &mut M,
    func_refs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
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
        IrOp::PinBuffer {
            container,
            kind,
            writable,
            len_local,
        } => {
            let c = get(*container, builder);
            let kv = builder.ins().iconst(types::I8, i64::from(*kind));
            let wv = builder.ins().iconst(types::I8, i64::from(*writable));
            let len_slot = builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
            let len_addr = builder.ins().stack_addr(ptr_ty, len_slot, 0);
            let raw_ptr = call_rt(
                rt.pin_buffer,
                &[c, kv, wv, len_addr],
                obj_module,
                func_refs,
                builder,
            );
            let elem_len = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), len_addr, 0);
            if let Some(&lvar) = local_vars.get(len_local.index()) {
                builder.def_var(lvar, elem_len);
            }
            raw_ptr
        }
        IrOp::BufLoadBool(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let addr = builder.ins().iadd(p, i);
            let b = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), addr, 0);
            builder.ins().icmp_imm_s(IntCC::NotEqual, b, 0)
        }
        IrOp::BufLoadI64(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let off = builder.ins().ishl_imm_u(i, 3);
            let addr = builder.ins().iadd(p, off);
            builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), addr, 0)
        }
        IrOp::BufLoadF64(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let off = builder.ins().ishl_imm_u(i, 3);
            let addr = builder.ins().iadd(p, off);
            builder
                .ins()
                .load(types::F64, MemFlagsData::trusted(), addr, 0)
        }
        IrOp::BufLoadU8(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let addr = builder.ins().iadd(p, i);
            let b = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), addr, 0);
            builder.ins().uextend(types::I64, b)
        }
        IrOp::BufLoadI32(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let off = builder.ins().ishl_imm_u(i, 2);
            let addr = builder.ins().iadd(p, off);
            let v = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), addr, 0);
            builder.ins().sextend(types::I64, v)
        }
        IrOp::BufLoadF32(ptr, idx) => {
            let (p, i) = (get(*ptr, builder), get(*idx, builder));
            let off = builder.ins().ishl_imm_u(i, 2);
            let addr = builder.ins().iadd(p, off);
            let v = builder
                .ins()
                .load(types::F32, MemFlagsData::trusted(), addr, 0);
            builder.ins().fpromote(types::F64, v)
        }
        IrOp::BufStoreBool(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let addr = builder.ins().iadd(p, i);
            builder.ins().store(MemFlagsData::trusted(), v, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufStoreI64(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let off = builder.ins().ishl_imm_u(i, 3);
            let addr = builder.ins().iadd(p, off);
            builder.ins().store(MemFlagsData::trusted(), v, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufStoreF64(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let off = builder.ins().ishl_imm_u(i, 3);
            let addr = builder.ins().iadd(p, off);
            builder.ins().store(MemFlagsData::trusted(), v, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufStoreU8(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let addr = builder.ins().iadd(p, i);
            let b = builder.ins().ireduce(types::I8, v);
            builder.ins().store(MemFlagsData::trusted(), b, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufStoreI32(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let off = builder.ins().ishl_imm_u(i, 2);
            let addr = builder.ins().iadd(p, off);
            let w = builder.ins().ireduce(types::I32, v);
            builder.ins().store(MemFlagsData::trusted(), w, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufStoreF32(ptr, idx, val) => {
            let (p, i, v) = (get(*ptr, builder), get(*idx, builder), get(*val, builder));
            let off = builder.ins().ishl_imm_u(i, 2);
            let addr = builder.ins().iadd(p, off);
            let f = builder.ins().fdemote(types::F32, v);
            builder.ins().store(MemFlagsData::trusted(), f, addr, 0);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::IsInt(val) => {
            let bits = get(*val, builder);
            let tag_mask = builder
                .ins()
                .iconst(types::I64, 0xFFFF_0000_0000_0000u64 as i64);
            let int_tag = builder
                .ins()
                .iconst(types::I64, 0xFFFA_0000_0000_0000u64 as i64);
            let masked = builder.ins().band(bits, tag_mask);
            builder.ins().icmp(IntCC::Equal, masked, int_tag)
        }
        IrOp::IsFloat(val) => {
            let bits = get(*val, builder);
            let qnan = builder
                .ins()
                .iconst(types::I64, 0xFFF8_0000_0000_0000u64 as i64);
            let masked = builder.ins().band(bits, qnan);
            builder.ins().icmp(IntCC::NotEqual, masked, qnan)
        }
        IrOp::IsBool(val) => {
            let bits = get(*val, builder);
            let tag_mask = builder
                .ins()
                .iconst(types::I64, 0xFFFF_0000_0000_0000u64 as i64);
            let bool_tag = builder
                .ins()
                .iconst(types::I64, 0xFFF9_0000_0000_0000u64 as i64);
            let masked = builder.ins().band(bits, tag_mask);
            builder.ins().icmp(IntCC::Equal, masked, bool_tag)
        }
        IrOp::ValEqBits(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            builder.ins().icmp(IntCC::Equal, x, y)
        }
        IrOp::PgoInit(path) => {
            let (p, l) = get_bytes_ptr_len(path.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.pgo_init, &[p, l], obj_module, func_refs, builder);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::PgoRecordParam {
            fn_name,
            param_idx,
            val,
        } => {
            let (p, l) = get_bytes_ptr_len(fn_name.as_bytes(), data_pool, obj_module, builder)?;
            let idx = builder.ins().iconst(types::I32, i64::from(*param_idx));
            let v = get(*val, builder);
            call_rt(
                rt.pgo_record_param,
                &[p, l, idx, v],
                obj_module,
                func_refs,
                builder,
            );
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::PgoRecordBranch {
            fn_name,
            site_id,
            taken,
        } => {
            let (p, l) = get_bytes_ptr_len(fn_name.as_bytes(), data_pool, obj_module, builder)?;
            let sid = builder.ins().iconst(types::I32, i64::from(*site_id));
            let t = get(*taken, builder);
            call_rt(
                rt.pgo_record_branch,
                &[p, l, sid, t],
                obj_module,
                func_refs,
                builder,
            );
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::PgoRecordCall {
            fn_name,
            site_id,
            callee,
        } => {
            let (p, l) = get_bytes_ptr_len(fn_name.as_bytes(), data_pool, obj_module, builder)?;
            let sid = builder.ins().iconst(types::I32, i64::from(*site_id));
            let c = get(*callee, builder);
            call_rt(
                rt.pgo_record_call,
                &[p, l, sid, c],
                obj_module,
                func_refs,
                builder,
            );
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::BufAllocF64(len) => {
            let n = get(*len, builder);
            call_rt(rt.buf_alloc_f64, &[n], obj_module, func_refs, builder)
        }
        IrOp::BufAllocI64(len) => {
            let n = get(*len, builder);
            call_rt(rt.buf_alloc_i64, &[n], obj_module, func_refs, builder)
        }
        IrOp::FusedDotF64(a, b) => {
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(rt.fused_dot_f64, &[x, y], obj_module, func_refs, builder)
        }
        IrOp::FusedBufEval {
            op_tag,
            a,
            b,
            c,
            s0,
            s1,
            s2,
            bias,
        } => {
            let tv = builder.ins().iconst(types::I8, i64::from(*op_tag));
            let (va, vb, vc) = (get(*a, builder), get(*b, builder), get(*c, builder));
            let fs0 = builder.ins().f64const(*s0);
            let fs1 = builder.ins().f64const(*s1);
            let fs2 = builder.ins().f64const(*s2);
            let fb = builder.ins().f64const(*bias);
            call_rt(
                rt.fused_buf_eval,
                &[tv, va, vb, vc, fs0, fs1, fs2, fb],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::FusedBufReduce { op_tag, a, b } => {
            let tv = builder.ins().iconst(types::I8, i64::from(*op_tag));
            let (va, vb) = (get(*a, builder), get(*b, builder));
            call_rt(
                rt.fused_buf_reduce,
                &[tv, va, vb],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::FusedBufWhere {
            cmp_tag,
            a,
            b,
            x,
            y,
            thresh,
            limit,
        } => {
            let tv = builder.ins().iconst(types::I8, i64::from(*cmp_tag));
            let (va, vb, vx, vy, vlim) = (
                get(*a, builder),
                get(*b, builder),
                get(*x, builder),
                get(*y, builder),
                get(*limit, builder),
            );
            let fth = builder.ins().f64const(*thresh);
            call_rt(
                rt.fused_buf_where,
                &[tv, va, vb, vx, vy, fth, vlim],
                obj_module,
                func_refs,
                builder,
            )
        }
        _ => unreachable!("non buffer/guard/pgo op routed to emit_op_buffer"),
    };
    Ok(out)
}
