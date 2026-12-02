//! Containers, slicing, iteration, classes, attributes, formatting, exceptions, and generators.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, Type, Value, types};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{FuncId as ClifFuncId, Module};
use rustc_hash::FxHashMap;

use pyc_ir::{IrOp, IrType, ValueId};
use pyc_rt::PyVal;

use super::runtime_sigs::RuntimeSymbols;
use super::{DataPool, clif_bytes_ptr_len, clif_call_rt, clif_get, clif_pack_u64_stack};

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_op_containers<M: Module>(
    op: &IrOp,
    val_map: &FxHashMap<ValueId, Value>,
    val_types: &FxHashMap<ValueId, IrType>,
    func_id_offset: u32,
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
    let pack_u64_stack = |vals: &[Value], b: &mut FunctionBuilder<'_>| -> (Value, Value) {
        clif_pack_u64_stack(vals, ptr_ty, b)
    };

    let out = match op {
        // --- Containers, Indexing, Slicing & Unpacking ---
        IrOp::MakeList(vs) => {
            let vals: Vec<Value> = vs.iter().map(|&v| get(v, builder)).collect();
            let (p, l) = pack_u64_stack(&vals, builder);
            call_rt(rt.make_list, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::MakeTuple(vs) => {
            let vals: Vec<Value> = vs.iter().map(|&v| get(v, builder)).collect();
            let (p, l) = pack_u64_stack(&vals, builder);
            call_rt(rt.make_tuple, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::MakeSet(vs) => {
            let vals: Vec<Value> = vs.iter().map(|&v| get(v, builder)).collect();
            let (p, l) = pack_u64_stack(&vals, builder);
            call_rt(rt.make_set, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::MakeDict(pairs) => {
            let d = call_rt(rt.make_dict, &[], obj_module, func_refs, builder);
            for &(k, v) in pairs {
                let (kv, vv) = (get(k, builder), get(v, builder));
                call_rt(rt.dict_set, &[d, kv, vv], obj_module, func_refs, builder);
            }
            d
        }
        IrOp::ListAppend(l, v) => {
            let (a, b) = (get(*l, builder), get(*v, builder));
            call_rt(rt.list_append, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::ListExtend(l, v) => {
            let (a, b) = (get(*l, builder), get(*v, builder));
            call_rt(rt.list_extend, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::SetAdd(s, v) => {
            let (a, b) = (get(*s, builder), get(*v, builder));
            call_rt(rt.set_add, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::SetUpdate(s, v) => {
            let (a, b) = (get(*s, builder), get(*v, builder));
            call_rt(rt.set_update, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::DictSet(d, k, v) => {
            let (a, b, c) = (get(*d, builder), get(*k, builder), get(*v, builder));
            call_rt(rt.dict_set, &[a, b, c], obj_module, func_refs, builder)
        }
        IrOp::DictUpdate(d, o) => {
            let (a, b) = (get(*d, builder), get(*o, builder));
            call_rt(rt.dict_update, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::GetItem(o, k) => {
            let (a, b) = (get(*o, builder), get(*k, builder));
            call_rt(rt.getitem, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::SetItem(o, k, v) => {
            let (a, b, c) = (get(*o, builder), get(*k, builder), get(*v, builder));
            call_rt(rt.setitem, &[a, b, c], obj_module, func_refs, builder)
        }
        IrOp::DelItem(o, k) => {
            let (a, b) = (get(*o, builder), get(*k, builder));
            call_rt(rt.delitem, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::MakeSlice(lo, hi, st) => {
            let (a, b, c) = (get(*lo, builder), get(*hi, builder), get(*st, builder));
            call_rt(rt.make_slice, &[a, b, c], obj_module, func_refs, builder)
        }
        IrOp::SeqLen(v) => {
            let a = get(*v, builder);
            call_rt(rt.seq_len, &[a], obj_module, func_refs, builder)
        }
        IrOp::UnpackGet(s, idx) => {
            let a = get(*s, builder);
            let i = builder.ins().iconst(types::I64, *idx);
            call_rt(rt.unpack_get, &[a, i], obj_module, func_refs, builder)
        }
        IrOp::UnpackSlice(s, before, after) => {
            let a = get(*s, builder);
            let b = builder.ins().iconst(types::I64, *before);
            let c = builder.ins().iconst(types::I64, *after);
            call_rt(rt.unpack_slice, &[a, b, c], obj_module, func_refs, builder)
        }
        IrOp::IsSequence(v) => {
            let a = get(*v, builder);
            call_rt(rt.is_sequence, &[a], obj_module, func_refs, builder)
        }
        IrOp::IsMapping(v) => {
            let a = get(*v, builder);
            call_rt(rt.is_mapping, &[a], obj_module, func_refs, builder)
        }

        // --- Iteration ---
        IrOp::GetIter(v) => {
            let a = get(*v, builder);
            call_rt(rt.get_iter, &[a], obj_module, func_refs, builder)
        }
        IrOp::IterNext(v) => {
            let a = get(*v, builder);
            call_rt(rt.iter_next, &[a], obj_module, func_refs, builder)
        }
        IrOp::ListIterNext(lst, idx) => {
            let l = get(*lst, builder);
            let i = get(*idx, builder);
            call_rt(rt.list_iter_next, &[l, i], obj_module, func_refs, builder)
        }
        IrOp::IsStopIter(v) => {
            let a = get(*v, builder);
            let stop_c = builder
                .ins()
                .iconst(types::I64, PyVal::STOP_ITER.to_bits() as i64);
            builder.ins().icmp(IntCC::Equal, a, stop_c)
        }

        // --- Classes & Attributes ---
        IrOp::PrepareClass {
            name,
            bases,
            keywords,
        } => {
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let bvals: Vec<Value> = bases.iter().map(|&v| get(v, builder)).collect();
            let (bp, bl) = pack_u64_stack(&bvals, builder);
            let bases_list = call_rt(rt.make_list, &[bp, bl], obj_module, func_refs, builder);
            let kw_dict = call_rt(rt.make_dict, &[], obj_module, func_refs, builder);
            for (kn, kv) in keywords {
                let (kp, kl) = get_bytes_ptr_len(kn.as_bytes(), data_pool, obj_module, builder)?;
                let kstr = call_rt(rt.const_str, &[kp, kl], obj_module, func_refs, builder);
                let vv = get(*kv, builder);
                call_rt(
                    rt.dict_set,
                    &[kw_dict, kstr, vv],
                    obj_module,
                    func_refs,
                    builder,
                );
            }
            call_rt(
                rt.prepare_class,
                &[np, nl, bases_list, kw_dict],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::MakeClass {
            name,
            bases,
            dict,
            keywords,
        } => {
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let bvals: Vec<Value> = bases.iter().map(|&v| get(v, builder)).collect();
            let (bp, bl) = pack_u64_stack(&bvals, builder);
            let bases_list = call_rt(rt.make_list, &[bp, bl], obj_module, func_refs, builder);
            let dv = get(*dict, builder);
            let kw_dict = call_rt(rt.make_dict, &[], obj_module, func_refs, builder);
            for (kn, kv) in keywords {
                let (kp, kl) = get_bytes_ptr_len(kn.as_bytes(), data_pool, obj_module, builder)?;
                let kstr = call_rt(rt.const_str, &[kp, kl], obj_module, func_refs, builder);
                let vv = get(*kv, builder);
                call_rt(
                    rt.dict_set,
                    &[kw_dict, kstr, vv],
                    obj_module,
                    func_refs,
                    builder,
                );
            }
            call_rt(
                rt.make_class,
                &[np, nl, bases_list, dv, kw_dict],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::GetAttr(obj, name) => {
            static NEXT_IC_SLOT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(0);
            let slot_id = NEXT_IC_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let o = get(*obj, builder);
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let sv = builder.ins().iconst(types::I32, i64::from(slot_id));
            call_rt(
                rt.getattr_ic,
                &[o, np, nl, sv],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::SetAttr(obj, name, val) => {
            static NEXT_SET_IC_SLOT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(16_384);
            let slot_id = NEXT_SET_IC_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (o, v) = (get(*obj, builder), get(*val, builder));
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let sv = builder.ins().iconst(types::I32, i64::from(slot_id));
            call_rt(
                rt.setattr_ic,
                &[o, np, nl, v, sv],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::DelAttr(obj, name) => {
            let o = get(*obj, builder);
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.delattr, &[o, np, nl], obj_module, func_refs, builder)
        }

        // --- String Formatting ---
        IrOp::FormatValue {
            value,
            conversion,
            spec,
        } => {
            let v = get(*value, builder);
            let conv = builder.ins().iconst(types::I8, i64::from(*conversion));
            let sp = get(*spec, builder);
            call_rt(
                rt.format_value,
                &[v, conv, sp],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::StrConcat(parts) => {
            let vals: Vec<Value> = parts.iter().map(|&v| get(v, builder)).collect();
            let (p, l) = pack_u64_stack(&vals, builder);
            call_rt(rt.str_concat, &[p, l], obj_module, func_refs, builder)
        }

        // --- Exceptions ---
        IrOp::CheckExc => call_rt(rt.check_exc, &[], obj_module, func_refs, builder),
        IrOp::GetExc => call_rt(rt.get_exc, &[], obj_module, func_refs, builder),
        IrOp::ClearExc => call_rt(rt.clear_exc, &[], obj_module, func_refs, builder),
        IrOp::Raise(opt) => {
            let (flag, val) = match opt {
                Some(v) => (builder.ins().iconst(types::I8, 1), get(*v, builder)),
                None => (
                    builder.ins().iconst(types::I8, 0),
                    builder
                        .ins()
                        .iconst(types::I64, PyVal::NONE.to_bits() as i64),
                ),
            };
            call_rt(rt.raise, &[flag, val], obj_module, func_refs, builder)
        }
        IrOp::RaiseFrom(exc, cause) => {
            let (e, c) = (get(*exc, builder), get(*cause, builder));
            call_rt(rt.raise_from, &[e, c], obj_module, func_refs, builder)
        }
        IrOp::RaiseStatic { exc_type, msg } => {
            let (ep, el) = get_bytes_ptr_len(exc_type.as_bytes(), data_pool, obj_module, builder)?;
            let (mp, ml) = get_bytes_ptr_len(msg.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(
                rt.raise_static,
                &[ep, el, mp, ml],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::FastPrint(args) => {
            if args.len() == 1 {
                let v = get(args[0], builder);
                call_rt(rt.print_one, &[v], obj_module, func_refs, builder)
            } else {
                let vals: Vec<Value> = args.iter().map(|&v| get(v, builder)).collect();
                let (p, l) = pack_u64_stack(&vals, builder);
                call_rt(rt.print_many, &[p, l], obj_module, func_refs, builder)
            }
        }
        IrOp::PushHandledExc(exc) => {
            let e = get(*exc, builder);
            call_rt(rt.push_handled_exc, &[e], obj_module, func_refs, builder)
        }
        IrOp::PopHandledExc => call_rt(rt.pop_handled_exc, &[], obj_module, func_refs, builder),
        IrOp::FrameSetLocal(name, val) => {
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let raw = get(*val, builder);
            let vty = val_types.get(val).copied().unwrap_or(IrType::Dyn);
            let boxed = match vty {
                IrType::Dyn => raw,
                IrType::Int64 => call_rt(rt.box_int, &[raw], obj_module, func_refs, builder),
                IrType::Float64 => call_rt(rt.box_float, &[raw], obj_module, func_refs, builder),
                IrType::Bool => call_rt(rt.box_bool, &[raw], obj_module, func_refs, builder),
            };
            call_rt(
                rt.frame_set_local,
                &[np, nl, boxed],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::ExcMatches(exc, ty) => {
            let (a, b) = (get(*exc, builder), get(*ty, builder));
            call_rt(rt.exc_matches, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::ExcGroupSplit(exc, ty) => {
            let (a, b) = (get(*exc, builder), get(*ty, builder));
            call_rt(rt.exc_group_split, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::AssertFail(opt) => {
            let (flag, val) = match opt {
                Some(v) => (builder.ins().iconst(types::I8, 1), get(*v, builder)),
                None => (
                    builder.ins().iconst(types::I8, 0),
                    builder
                        .ins()
                        .iconst(types::I64, PyVal::NONE.to_bits() as i64),
                ),
            };
            call_rt(rt.assert_fail, &[flag, val], obj_module, func_refs, builder)
        }

        // --- Generators & Coroutines (Phase 8) ---
        IrOp::MakeGenerator {
            resume_func,
            kind,
            name,
            num_slots,
            init_args,
        } => {
            let global_fid = resume_func.0.saturating_add(func_id_offset);
            let fid_v = builder.ins().iconst(types::I32, i64::from(global_fid));
            let kind_v = builder.ins().iconst(types::I8, i64::from(*kind));
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let slots_v = builder.ins().iconst(types::I32, i64::from(*num_slots));
            let vals: Vec<Value> = init_args.iter().map(|&a| get(a, builder)).collect();
            let (ap, al) = pack_u64_stack(&vals, builder);
            call_rt(
                rt.make_generator,
                &[fid_v, kind_v, np, nl, slots_v, ap, al],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::GenGetState(g) => {
            let gv = get(*g, builder);
            call_rt(rt.gen_get_state, &[gv], obj_module, func_refs, builder)
        }
        IrOp::GenSetState(g, st) => {
            let gv = get(*g, builder);
            let sv = builder.ins().iconst(types::I64, *st);
            call_rt(rt.gen_set_state, &[gv, sv], obj_module, func_refs, builder)
        }
        IrOp::GenLoadSlot(g, idx) => {
            let gv = get(*g, builder);
            let iv = builder.ins().iconst(types::I32, i64::from(*idx));
            call_rt(rt.gen_load_slot, &[gv, iv], obj_module, func_refs, builder)
        }
        IrOp::GenStoreSlot(g, idx, v) => {
            let (gv, vv) = (get(*g, builder), get(*v, builder));
            let iv = builder.ins().iconst(types::I32, i64::from(*idx));
            call_rt(
                rt.gen_store_slot,
                &[gv, iv, vv],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::GenFinish(g, rv) => {
            let (gv, val) = (get(*g, builder), get(*rv, builder));
            call_rt(rt.gen_finish, &[gv, val], obj_module, func_refs, builder)
        }
        IrOp::SubIterSend(sub, sent) => {
            let (a, b) = (get(*sub, builder), get(*sent, builder));
            call_rt(rt.subiter_send, &[a, b], obj_module, func_refs, builder)
        }
        IrOp::LastStopValue => call_rt(rt.last_stop_value, &[], obj_module, func_refs, builder),
        IrOp::GetAwaitable(v) => {
            let a = get(*v, builder);
            call_rt(rt.get_awaitable, &[a], obj_module, func_refs, builder)
        }
        IrOp::GenSuspend { .. } => {
            return Err("unsplit GenSuspend reached Cranelift codegen".to_owned());
        }
        _ => unreachable!("non container/object/exc op routed to emit_op_containers"),
    };
    Ok(out)
}
