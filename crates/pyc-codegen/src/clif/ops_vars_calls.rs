//! Dynamic ops, locals/globals/imports/cells, function calls, deopt dispatch, and native FFI calls.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, InstBuilder, MemFlagsData, Signature, StackSlotData, StackSlotKind, Type, Value,
    types,
};
use cranelift_frontend::{FunctionBuilder, Variable};
use cranelift_module::{FuncId as ClifFuncId, Module};
use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{FuncId, IrFunction, IrModule, IrOp, IrType, NativeTy, ValueId};
use pyc_rt::PyVal;

use super::driver::{default_clif_val, encode_binop, encode_cmp, encode_unaryop, lookup_val};
use super::runtime_sigs::RuntimeSymbols;
use super::{
    DataPool, clif_bytes_ptr_len, clif_call_rt, clif_get, clif_pack_u64_stack, ir_to_clif_type,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_call_direct<M: Module>(
    func: FuncId,
    args: &[ValueId],
    result_ty: IrType,
    fused_box: Option<IrType>,
    cur_fn_id: FuncId,
    deopt_bb: Option<cranelift_codegen::ir::Block>,
    val_map: &FxHashMap<ValueId, Value>,
    ir_module: &IrModule,
    fn_ids: &[ClifFuncId],
    inner_fn_ids: &FxHashMap<FuncId, ClifFuncId>,
    rt: &RuntimeSymbols,
    ptr_ty: Type,
    data_pool: &mut DataPool,
    obj_module: &mut M,
    func_refs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
    builder: &mut FunctionBuilder<'_>,
) -> Result<Value, String> {
    let target_fn = &ir_module.functions[func.index()];
    let target_cfid = fn_ids[func.index()];
    let target_inner_cfid = inner_fn_ids.get(&func).copied();
    let arg_vals: Vec<Value> = args
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let expected_ty = target_fn.param_types.get(i).copied().unwrap_or(IrType::Dyn);
            lookup_val(a, expected_ty, val_map, builder)
        })
        .collect();

    let call_rt = |fid: ClifFuncId,
                   cargs: &[Value],
                   obj_mod: &mut M,
                   frefs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                   b: &mut FunctionBuilder<'_>|
     -> Value {
        let fref = *frefs
            .entry(fid)
            .or_insert_with(|| obj_mod.declare_func_in_func(fid, b.func));
        let call = b.ins().call(fref, cargs);
        b.inst_results(call)
            .first()
            .copied()
            .unwrap_or_else(|| b.ins().iconst(types::I64, PyVal::NONE.to_bits() as i64))
    };

    let box_scalar = |v: Value,
                      ty: IrType,
                      obj_mod: &mut M,
                      frefs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                      b: &mut FunctionBuilder<'_>|
     -> Value {
        match ty {
            IrType::Dyn => v,
            IrType::Int64 => call_rt(rt.box_int, &[v], obj_mod, frefs, b),
            IrType::Float64 => call_rt(rt.box_float, &[v], obj_mod, frefs, b),
            IrType::Bool => call_rt(rt.box_bool, &[v], obj_mod, frefs, b),
        }
    };

    let unbox_if_needed = |v: Value,
                           ty: IrType,
                           obj_mod: &mut M,
                           frefs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                           b: &mut FunctionBuilder<'_>|
     -> Value {
        match ty {
            IrType::Dyn => v,
            IrType::Int64 => call_rt(rt.unbox_int, &[v], obj_mod, frefs, b),
            IrType::Float64 => call_rt(rt.unbox_float, &[v], obj_mod, frefs, b),
            IrType::Bool => call_rt(rt.unbox_bool, &[v], obj_mod, frefs, b),
        }
    };

    let is_pure_self_rec = func == cur_fn_id && ir_module.functions[cur_fn_id.index()].is_pure;

    // Fast path: direct pure self-recursive call inside `$inner` — ZERO FFI calls!
    if is_pure_self_rec
        && fused_box.is_none()
        && let (Some(inner_cfid), Some(dbb)) = (target_inner_cfid, deopt_bb)
    {
        let fref = *func_refs
            .entry(inner_cfid)
            .or_insert_with(|| obj_module.declare_func_in_func(inner_cfid, builder.func));
        let call = builder.ins().call(fref, &arg_vals);
        let results = builder.inst_results(call);
        let raw_ret = results[0];
        let ov_flag = results[1];
        let ok_bb = builder.create_block();
        builder.ins().brif(ov_flag, dbb, &[], ok_bb, &[]);
        builder.switch_to_block(ok_bb);
        return Ok(raw_ret);
    }

    let need_epoch = target_fn.global_name.is_some() && !is_pure_self_rec;
    let need_deopt = !ir_module.fast_i64 && target_fn.is_pure && target_fn.deopt_fallback.is_some();

    if !need_epoch && !need_deopt {
        let fref = *func_refs
            .entry(target_cfid)
            .or_insert_with(|| obj_module.declare_func_in_func(target_cfid, builder.func));
        let call = builder.ins().call(fref, &arg_vals);
        let raw = builder
            .inst_results(call)
            .first()
            .copied()
            .unwrap_or_else(|| default_clif_val(result_ty, builder));
        return Ok(if let Some(bty) = fused_box {
            box_scalar(raw, bty, obj_module, func_refs, builder)
        } else {
            raw
        });
    }

    let out_ir_ty = if fused_box.is_some() {
        IrType::Dyn
    } else {
        result_ty
    };
    let merge_bb = builder.create_block();
    builder.append_block_param(merge_bb, ir_to_clif_type(out_ir_ty));

    if need_epoch && let Some(ref gname) = target_fn.global_name {
        let ep = call_rt(rt.global_fn_epoch, &[], obj_module, func_refs, builder);
        let patched = builder.ins().icmp_imm_s(IntCC::NotEqual, ep, 0);
        let patch_bb = builder.create_block();
        let fast_bb = builder.create_block();
        builder.ins().brif(patched, patch_bb, &[], fast_bb, &[]);

        builder.switch_to_block(patch_bb);
        if fused_box.is_none()
            && result_ty != IrType::Dyn
            && let Some(dbb) = deopt_bb
        {
            builder.ins().jump(dbb, &[]);
        } else {
            let boxed_args: Vec<Value> = arg_vals
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let pty = target_fn.param_types.get(i).copied().unwrap_or(IrType::Dyn);
                    box_scalar(v, pty, obj_module, func_refs, builder)
                })
                .collect();
            let did = data_pool.intern(obj_module, gname.as_bytes())?;
            let gv = obj_module.declare_data_in_func(did, builder.func);
            let gp = builder.ins().symbol_value(ptr_ty, gv);
            let gl = builder.ins().iconst(ptr_ty, gname.len() as i64);
            let callee = call_rt(rt.load_global, &[gp, gl], obj_module, func_refs, builder);
            let (ap, al) = if boxed_args.is_empty() {
                (
                    builder.ins().iconst(ptr_ty, 0),
                    builder.ins().iconst(types::I32, 0),
                )
            } else {
                let byte_size = u32::try_from(boxed_args.len() * 8).unwrap_or(8);
                let slot = builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    byte_size,
                    3,
                ));
                for (i, &bv) in boxed_args.iter().enumerate() {
                    let off = i32::try_from(i * 8).unwrap_or(0);
                    builder.ins().stack_store(ptr_ty, bv, slot, off);
                }
                (
                    builder.ins().stack_addr(ptr_ty, slot, 0),
                    builder
                        .ins()
                        .iconst(types::I32, i64::try_from(boxed_args.len()).unwrap_or(0)),
                )
            };
            let dyn_res = call_rt(
                rt.call_dyn,
                &[callee, ap, al],
                obj_module,
                func_refs,
                builder,
            );
            let adapted = unbox_if_needed(dyn_res, out_ir_ty, obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[adapted.into()]);
        }

        builder.switch_to_block(fast_bb);
    }

    let (raw_ret, inner_ov) = if let Some(inner_cfid) = target_inner_cfid {
        let fref = *func_refs
            .entry(inner_cfid)
            .or_insert_with(|| obj_module.declare_func_in_func(inner_cfid, builder.func));
        let call = builder.ins().call(fref, &arg_vals);
        let results = builder.inst_results(call);
        (results[0], Some(results[1]))
    } else {
        let fref = *func_refs
            .entry(target_cfid)
            .or_insert_with(|| obj_module.declare_func_in_func(target_cfid, builder.func));
        let call = builder.ins().call(fref, &arg_vals);
        let raw = builder
            .inst_results(call)
            .first()
            .copied()
            .unwrap_or_else(|| default_clif_val(result_ty, builder));
        (raw, None)
    };

    if need_deopt {
        let deopted = match inner_ov {
            Some(ov) => ov,
            None => call_rt(rt.take_deopt, &[], obj_module, func_refs, builder),
        };
        if let Some(dbb) = deopt_bb {
            let ok_bb = builder.create_block();
            builder.ins().brif(deopted, dbb, &[], ok_bb, &[]);
            builder.switch_to_block(ok_bb);
        } else if let Some(orig_id) = target_fn.deopt_fallback {
            let fallback_bb = builder.create_block();
            let ok_bb = builder.create_block();
            builder.ins().brif(deopted, fallback_bb, &[], ok_bb, &[]);

            builder.switch_to_block(fallback_bb);
            let boxed_args: Vec<Value> = arg_vals
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let pty = target_fn.param_types.get(i).copied().unwrap_or(IrType::Dyn);
                    box_scalar(v, pty, obj_module, func_refs, builder)
                })
                .collect();
            let orig_cfid = fn_ids[orig_id.index()];
            let orig_ref = *func_refs
                .entry(orig_cfid)
                .or_insert_with(|| obj_module.declare_func_in_func(orig_cfid, builder.func));
            let orig_call = builder.ins().call(orig_ref, &boxed_args);
            let orig_ret = builder
                .inst_results(orig_call)
                .first()
                .copied()
                .unwrap_or_else(|| {
                    builder
                        .ins()
                        .iconst(types::I64, PyVal::NONE.to_bits() as i64)
                });
            let adapted = unbox_if_needed(orig_ret, out_ir_ty, obj_module, func_refs, builder);
            builder.ins().jump(merge_bb, &[adapted.into()]);

            builder.switch_to_block(ok_bb);
        }
    }

    let final_fast = if let Some(bty) = fused_box {
        box_scalar(raw_ret, bty, obj_module, func_refs, builder)
    } else {
        raw_ret
    };
    builder.ins().jump(merge_bb, &[final_fast.into()]);
    builder.switch_to_block(merge_bb);
    Ok(builder.block_params(merge_bb)[0])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_op_vars_calls<M: Module>(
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
    let _ = (fn_params, nonzero_floats);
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
        IrOp::CallMethod {
            obj,
            attr,
            args,
            ic_slot,
        } => {
            static NEXT_METHOD_IC_SLOT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(16_384);
            let slot_id = if *ic_slot != 0 {
                *ic_slot
            } else {
                NEXT_METHOD_IC_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            };
            let o = get(*obj, builder);
            let (np, nl) = get_bytes_ptr_len(attr.as_bytes(), data_pool, obj_module, builder)?;
            let arg_vals: Vec<Value> = args.iter().map(|&a| get(a, builder)).collect();
            let (ap, al) = pack_u64_stack(&arg_vals, builder);
            let sv = builder.ins().iconst(types::I32, i64::from(slot_id));
            call_rt(
                rt.call_method_ic,
                &[o, np, nl, ap, al, sv],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::PicMethodId {
            obj,
            attr,
            ic_slot,
            preload_spec,
        } => {
            static NEXT_PIC_PROBE_SLOT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(24_576);
            let slot_id = if *ic_slot != 0 {
                *ic_slot
            } else {
                NEXT_PIC_PROBE_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            };
            let o = get(*obj, builder);
            let (np, nl) = get_bytes_ptr_len(attr.as_bytes(), data_pool, obj_module, builder)?;
            let sv = builder.ins().iconst(types::I32, i64::from(slot_id));
            if preload_spec.is_empty() {
                call_rt(
                    rt.pic_method_func_id,
                    &[o, np, nl, sv],
                    obj_module,
                    func_refs,
                    builder,
                )
            } else {
                let (sp, sl) =
                    get_bytes_ptr_len(preload_spec.as_bytes(), data_pool, obj_module, builder)?;
                let out_addr = if let Some(ss) = pic_preload_slot {
                    builder.ins().stack_addr(ptr_ty, ss, 0)
                } else {
                    builder.ins().iconst(ptr_ty, 0)
                };
                call_rt(
                    rt.pic_method_attrs,
                    &[o, np, nl, sv, sp, sl, out_addr],
                    obj_module,
                    func_refs,
                    builder,
                )
            }
        }
        IrOp::PicPreload(k) => {
            if let Some(ss) = pic_preload_slot {
                let off = i32::from(*k) * 8;
                builder.ins().stack_load(ptr_ty, types::I64, ss, off)
            } else {
                builder
                    .ins()
                    .iconst(types::I64, PyVal::NONE.to_bits() as i64)
            }
        }
        // --- Dynamic operations ---
        IrOp::DynBinOp(kind, a, b) => {
            let code = builder
                .ins()
                .iconst(types::I8, i64::from(encode_binop(*kind)));
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(rt.dyn_binop, &[code, x, y], obj_module, func_refs, builder)
        }
        IrOp::DynInplaceBinOp(kind, a, b) => {
            let code = builder
                .ins()
                .iconst(types::I8, i64::from(encode_binop(*kind)));
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(
                rt.dyn_inplace_binop,
                &[code, x, y],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::DynUnaryOp(kind, a) => {
            let code = builder
                .ins()
                .iconst(types::I8, i64::from(encode_unaryop(*kind)));
            let x = get(*a, builder);
            call_rt(rt.dyn_unaryop, &[code, x], obj_module, func_refs, builder)
        }
        IrOp::DynCmp(kind, a, b) => {
            let code = builder
                .ins()
                .iconst(types::I8, i64::from(encode_cmp(*kind)));
            let (x, y) = (get(*a, builder), get(*b, builder));
            call_rt(rt.dyn_cmp, &[code, x, y], obj_module, func_refs, builder)
        }
        IrOp::DynTruthy(a) => {
            let x = get(*a, builder);
            call_rt(rt.dyn_truthy, &[x], obj_module, func_refs, builder)
        }

        // --- Variables, Globals, Imports & Cells ---
        IrOp::LoadLocal(loc) => builder.use_var(local_vars[loc.index()]),
        IrOp::StoreLocal(loc, v) => {
            let val = get(*v, builder);
            if ir_fn.locals[loc.index()].ty == IrType::Dyn {
                let old = builder.use_var(local_vars[loc.index()]);
                let tag_mask = builder.ins().iconst(types::I64, -281_474_976_710_656_i64);
                let tag_obj = builder.ins().iconst(types::I64, -1_407_374_883_553_280_i64);
                let old_m = builder.ins().band(old, tag_mask);
                let old_is_obj = builder.ins().icmp(IntCC::Equal, old_m, tag_obj);
                let new_m = builder.ins().band(val, tag_mask);
                let new_is_obj = builder.ins().icmp(IntCC::Equal, new_m, tag_obj);
                let need_rc = builder.ins().bor(old_is_obj, new_is_obj);
                let slow_bb = builder.create_block();
                let done_bb = builder.create_block();
                builder.ins().brif(need_rc, slow_bb, &[], done_bb, &[]);
                builder.switch_to_block(slow_bb);
                builder.seal_block(slow_bb);
                call_rt(
                    rt.store_local_rc,
                    &[old, val],
                    obj_module,
                    func_refs,
                    builder,
                );
                builder.ins().jump(done_bb, &[]);
                builder.switch_to_block(done_bb);
                builder.seal_block(done_bb);
            }
            builder.def_var(local_vars[loc.index()], val);
            builder
                .ins()
                .iconst(types::I64, PyVal::NONE.to_bits() as i64)
        }
        IrOp::LoadGlobal(name) => {
            let (p, l) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.load_global, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::StoreGlobal(name, v) => {
            let (p, l) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            let val = get(*v, builder);
            call_rt(
                rt.store_global,
                &[p, l, val],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::DelGlobal(name) => {
            let (p, l) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.del_global, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::ImportModule(name) => {
            let (p, l) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(rt.import_module, &[p, l], obj_module, func_refs, builder)
        }
        IrOp::ImportFromAttr(mod_val, attr) => {
            let mv = get(*mod_val, builder);
            let (p, l) = get_bytes_ptr_len(attr.as_bytes(), data_pool, obj_module, builder)?;
            call_rt(
                rt.import_from_attr,
                &[mv, p, l],
                obj_module,
                func_refs,
                builder,
            )
        }
        IrOp::ImportStar(mod_val) => {
            let mv = get(*mod_val, builder);
            call_rt(rt.import_star, &[mv], obj_module, func_refs, builder)
        }
        IrOp::MakeCell(v) => {
            let val = get(*v, builder);
            call_rt(rt.make_cell, &[val], obj_module, func_refs, builder)
        }
        IrOp::LoadCell(c) => {
            let cell = get(*c, builder);
            call_rt(rt.load_cell, &[cell], obj_module, func_refs, builder)
        }
        IrOp::StoreCell(c, v) => {
            let (cell, val) = (get(*c, builder), get(*v, builder));
            call_rt(rt.store_cell, &[cell, val], obj_module, func_refs, builder)
        }
        IrOp::LoadClosureEnv(idx) => {
            let i = builder.ins().iconst(types::I32, i64::from(*idx));
            call_rt(rt.load_env, &[i], obj_module, func_refs, builder)
        }
        IrOp::MakeFunc {
            func,
            name,
            captures,
            defaults,
            kw_defaults,
            param_names,
            kwonly_count,
            has_vararg,
            has_kwarg,
        } => {
            let global_fid = func.0.saturating_add(func_id_offset);
            let fid_v = builder.ins().iconst(types::I32, i64::from(global_fid));
            let (np, nl) = get_bytes_ptr_len(name.as_bytes(), data_pool, obj_module, builder)?;

            let cap_vals: Vec<Value> = captures.iter().map(|&v| get(v, builder)).collect();
            let (cp, cl) = pack_u64_stack(&cap_vals, builder);
            let caps_list = call_rt(rt.make_list, &[cp, cl], obj_module, func_refs, builder);

            let def_vals: Vec<Value> = defaults.iter().map(|&v| get(v, builder)).collect();
            let (dp, dl) = pack_u64_stack(&def_vals, builder);
            let defs_list = call_rt(rt.make_list, &[dp, dl], obj_module, func_refs, builder);

            let kw_dict = call_rt(rt.make_dict, &[], obj_module, func_refs, builder);
            for (kname, kv) in kw_defaults {
                let (kp, kl) = get_bytes_ptr_len(kname.as_bytes(), data_pool, obj_module, builder)?;
                let kstr = call_rt(rt.const_str, &[kp, kl], obj_module, func_refs, builder);
                let val = get(*kv, builder);
                call_rt(
                    rt.dict_set,
                    &[kw_dict, kstr, val],
                    obj_module,
                    func_refs,
                    builder,
                );
            }

            let mut pname_vals = Vec::with_capacity(param_names.len());
            for pn in param_names {
                let (pp, pl) = get_bytes_ptr_len(pn.as_bytes(), data_pool, obj_module, builder)?;
                let s = call_rt(rt.const_str, &[pp, pl], obj_module, func_refs, builder);
                pname_vals.push(s);
            }
            let (pnp, pnl) = pack_u64_stack(&pname_vals, builder);
            let pnames_list = call_rt(rt.make_list, &[pnp, pnl], obj_module, func_refs, builder);

            let kwc_v = builder.ins().iconst(types::I32, i64::from(*kwonly_count));
            let flags = u32::from(*has_vararg) | (u32::from(*has_kwarg) << 1);
            let flags_v = builder.ins().iconst(types::I32, i64::from(flags));

            call_rt(
                rt.make_func,
                &[
                    fid_v,
                    np,
                    nl,
                    caps_list,
                    defs_list,
                    kw_dict,
                    pnames_list,
                    kwc_v,
                    flags_v,
                ],
                obj_module,
                func_refs,
                builder,
            )
        }

        // --- Calls ---
        IrOp::CallDirect { func, args } => emit_call_direct(
            *func,
            args,
            result_ty,
            None,
            ir_fn.id,
            deopt_bb,
            val_map,
            ir_module,
            fn_ids,
            inner_fn_ids,
            rt,
            ptr_ty,
            data_pool,
            obj_module,
            func_refs,
            builder,
        )?,
        IrOp::CallDyn {
            callee,
            args,
            kw_names,
            kw_vals,
        } => {
            let c = get(*callee, builder);
            let arg_vals: Vec<Value> = args.iter().map(|&a| get(a, builder)).collect();
            if kw_names.is_empty() {
                let (ap, al) = pack_u64_stack(&arg_vals, builder);
                call_rt(rt.call_dyn, &[c, ap, al], obj_module, func_refs, builder)
            } else {
                let (ap, al) = pack_u64_stack(&arg_vals, builder);
                let args_list = call_rt(rt.make_list, &[ap, al], obj_module, func_refs, builder);
                let kw_dict = call_rt(rt.make_dict, &[], obj_module, func_refs, builder);
                for (kn, &kv) in kw_names.iter().zip(kw_vals.iter()) {
                    let (kp, kl) =
                        get_bytes_ptr_len(kn.as_bytes(), data_pool, obj_module, builder)?;
                    let kstr = call_rt(rt.const_str, &[kp, kl], obj_module, func_refs, builder);
                    let vv = get(kv, builder);
                    call_rt(
                        rt.dict_set,
                        &[kw_dict, kstr, vv],
                        obj_module,
                        func_refs,
                        builder,
                    );
                }
                call_rt(
                    rt.call_dyn_ex,
                    &[c, args_list, kw_dict],
                    obj_module,
                    func_refs,
                    builder,
                )
            }
        }
        IrOp::CallDynEx {
            callee,
            args_list,
            kwargs_dict,
        } => {
            let (c, a, k) = (
                get(*callee, builder),
                get(*args_list, builder),
                get(*kwargs_dict, builder),
            );
            call_rt(rt.call_dyn_ex, &[c, a, k], obj_module, func_refs, builder)
        }

        IrOp::CallNative {
            lib,
            sym,
            params,
            ret,
            args,
        } => {
            let clif_ty = |t: NativeTy| -> Type {
                match t {
                    NativeTy::Bool | NativeTy::I8 | NativeTy::U8 => types::I8,
                    NativeTy::I16 | NativeTy::U16 => types::I16,
                    NativeTy::I32 | NativeTy::U32 => types::I32,
                    NativeTy::F32 => types::F32,
                    NativeTy::F64 => types::F64,
                    _ => types::I64,
                }
            };
            // 1. Convert every argument to its C ABI register value.
            let mut need_exc_check = false;
            let mut call_args: Vec<Value> = Vec::with_capacity(args.len());
            for (i, &a) in args.iter().enumerate() {
                let pty = params.get(i).copied().unwrap_or(NativeTy::I64);
                let aty = val_types.get(&a).copied().unwrap_or(IrType::Dyn);
                let raw = get(a, builder);
                // Boxes scalar-typed values so checked helpers can validate/convert them.
                let boxed =
                    |raw: Value,
                     aty: IrType,
                     obj_module: &mut M,
                     func_refs: &mut FxHashMap<ClifFuncId, cranelift_codegen::ir::FuncRef>,
                     builder: &mut FunctionBuilder<'_>|
                     -> Value {
                        match aty {
                            IrType::Int64 => {
                                call_rt(rt.box_int, &[raw], obj_module, func_refs, builder)
                            }
                            IrType::Float64 => {
                                call_rt(rt.box_float, &[raw], obj_module, func_refs, builder)
                            }
                            IrType::Bool => {
                                let wide = builder.ins().uextend(types::I64, raw);
                                call_rt(rt.box_bool, &[wide], obj_module, func_refs, builder)
                            }
                            IrType::Dyn => raw,
                        }
                    };
                let v = if pty.is_int_class() {
                    let wide = match aty {
                        IrType::Int64 => raw,
                        IrType::Bool => builder.ins().uextend(types::I64, raw),
                        _ => {
                            need_exc_check = true;
                            let bx = boxed(raw, aty, obj_module, func_refs, builder);
                            call_rt(rt.native_arg_i64, &[bx], obj_module, func_refs, builder)
                        }
                    };
                    match pty {
                        NativeTy::Bool => builder.ins().icmp_imm_s(IntCC::NotEqual, wide, 0),
                        NativeTy::I8 | NativeTy::U8 => builder.ins().ireduce(types::I8, wide),
                        NativeTy::I16 | NativeTy::U16 => builder.ins().ireduce(types::I16, wide),
                        NativeTy::I32 | NativeTy::U32 => builder.ins().ireduce(types::I32, wide),
                        _ => wide,
                    }
                } else if matches!(pty, NativeTy::F32 | NativeTy::F64) {
                    let wide = match aty {
                        IrType::Float64 => raw,
                        IrType::Int64 => builder.ins().fcvt_from_sint(types::F64, raw),
                        _ => {
                            need_exc_check = true;
                            let bx = boxed(raw, aty, obj_module, func_refs, builder);
                            call_rt(rt.native_arg_f64, &[bx], obj_module, func_refs, builder)
                        }
                    };
                    if pty == NativeTy::F32 {
                        builder.ins().fdemote(types::F32, wide)
                    } else {
                        wide
                    }
                } else {
                    need_exc_check = true;
                    let bx = boxed(raw, aty, obj_module, func_refs, builder);
                    let code = builder.ins().iconst(types::I32, i64::from(pty.code()));
                    call_rt(
                        rt.native_arg_ptr,
                        &[bx, code],
                        obj_module,
                        func_refs,
                        builder,
                    )
                };
                call_args.push(v);
            }

            let res_ty = match ret.result_ir_type() {
                IrType::Float64 => types::F64,
                IrType::Bool => types::I8,
                _ => types::I64,
            };
            let merge_bb = builder.create_block();
            builder.append_block_param(merge_bb, res_ty);
            let skip_bb = builder.create_block();
            let call_bb = builder.create_block();
            let have_bb = builder.create_block();
            builder.append_block_param(have_bb, types::I64);
            let resolve_bb = builder.create_block();

            // 2. Abort the call (leaving the pending `TypeError`) when any conversion failed.
            if need_exc_check {
                let pending = call_rt(rt.check_exc, &[], obj_module, func_refs, builder);
                builder.ins().brif(pending, skip_bb, &[], call_bb, &[]);
            } else {
                builder.ins().jump(call_bb, &[]);
            }

            // 3. Load the cached function pointer; resolve through `dlopen`/`dlsym` on first use.
            builder.switch_to_block(call_bb);
            let slot_id = data_pool.native_slot(obj_module, lib, sym)?;
            let slot_gv = obj_module.declare_data_in_func(slot_id, builder.func);
            let slot_addr = builder.ins().symbol_value(ptr_ty, slot_gv);
            let cached = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), slot_addr, 0);
            builder
                .ins()
                .brif(cached, have_bb, &[cached.into()], resolve_bb, &[]);

            builder.switch_to_block(resolve_bb);
            let (lp, ll) = get_bytes_ptr_len(lib.as_bytes(), data_pool, obj_module, builder)?;
            let (sp, sl) = get_bytes_ptr_len(sym.as_bytes(), data_pool, obj_module, builder)?;
            let resolved = call_rt(
                rt.native_resolve,
                &[lp, ll, sp, sl],
                obj_module,
                func_refs,
                builder,
            );
            let slot_addr2 = builder.ins().symbol_value(ptr_ty, slot_gv);
            builder
                .ins()
                .store(MemFlagsData::trusted(), resolved, slot_addr2, 0);
            builder
                .ins()
                .brif(resolved, have_bb, &[resolved.into()], skip_bb, &[]);

            // 4. Direct indirect call through the System V ABI with unboxed register arguments.
            builder.switch_to_block(have_bb);
            let fn_ptr = builder.block_params(have_bb)[0];
            let mut sig = Signature::new(builder.func.signature.call_conv);
            for &t in params {
                let ap = AbiParam::new(clif_ty(t));
                sig.params.push(match t {
                    NativeTy::I8 | NativeTy::I16 => ap.sext(),
                    NativeTy::U8 | NativeTy::U16 | NativeTy::Bool => ap.uext(),
                    _ => ap,
                });
            }
            if *ret != NativeTy::Void {
                let rty = match ret {
                    NativeTy::CStr | NativeTy::Ptr => types::I64,
                    other => clif_ty(*other),
                };
                sig.returns.push(AbiParam::new(rty));
            }
            let sig_ref = builder.import_signature(sig);
            let call = builder.ins().call_indirect(sig_ref, fn_ptr, &call_args);
            let raw_ret = builder.inst_results(call).first().copied();
            let native_result = match (ret, raw_ret) {
                (NativeTy::Void, _) | (_, None) => builder
                    .ins()
                    .iconst(types::I64, PyVal::NONE.to_bits() as i64),
                (NativeTy::Bool, Some(r)) => builder.ins().icmp_imm_s(IntCC::NotEqual, r, 0),
                (NativeTy::I8, Some(r)) => builder.ins().sextend(types::I64, r),
                (NativeTy::I16, Some(r)) => builder.ins().sextend(types::I64, r),
                (NativeTy::I32, Some(r)) => builder.ins().sextend(types::I64, r),
                (NativeTy::U8 | NativeTy::U16 | NativeTy::U32, Some(r)) => {
                    builder.ins().uextend(types::I64, r)
                }
                (NativeTy::F32, Some(r)) => builder.ins().fpromote(types::F64, r),
                (NativeTy::CStr, Some(r)) => {
                    call_rt(rt.native_ret_cstr, &[r], obj_module, func_refs, builder)
                }
                (_, Some(r)) => r,
            };
            builder.ins().jump(merge_bb, &[native_result.into()]);

            // 5. Failure path: neutral zero result (`CheckExc` observes the pending exception).
            builder.switch_to_block(skip_bb);
            let zero = if res_ty == types::F64 {
                builder.ins().f64const(0.0)
            } else if res_ty == types::I8 {
                builder.ins().iconst(types::I8, 0)
            } else {
                builder
                    .ins()
                    .iconst(types::I64, PyVal::NONE.to_bits() as i64)
            };
            builder.ins().jump(merge_bb, &[zero.into()]);

            builder.switch_to_block(merge_bb);
            builder.block_params(merge_bb)[0]
        }
        _ => unreachable!("non vars/calls op routed to emit_op_vars_calls"),
    };
    Ok(out)
}
