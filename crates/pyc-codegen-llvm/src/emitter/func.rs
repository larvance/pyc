//! Per-function LLVM IR emission with immediate-value propagation, constant NaN-boxing,
//! CFG-wide same-line `tb_sync` deduplication, and consecutive `drain_temps` elision.

use std::fmt::Write as _;

use pyc_ir::{BlockId, IrFunction, IrModule, IrOp, IrType, Terminator, ValueId};
use pyc_rt::val::PyVal;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::helpers::{
    compute_live_setlines, compute_max_pack_len, default_llvm_val, fmt_val, format_f64_hex,
    last_llvm_label, llvm_ty, next_tmp, op_can_observe_line, op_may_alloc_temp, reachable_rpo,
};

use super::{InstEmitCtx, ModuleEmitter, NAN_TAG_MASK, NAN_TAG_OBJ};

struct PreseededVals {
    imm_vals: FxHashMap<ValueId, String>,
    non_obj_vals: FxHashSet<ValueId>,
}

/// Returns `true` for side-effecting IR ops whose SSA result is always `PyVal::NONE` and does not
/// need a materialised `add i64 0, NONE` instruction in LLVM IR.
fn is_void_none_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::SetLine(_)
            | IrOp::StoreLocal(_, _)
            | IrOp::StoreGlobal(_, _)
            | IrOp::DelGlobal(_)
            | IrOp::ImportStar(_)
            | IrOp::StoreCell(_, _)
            | IrOp::ListAppend(_, _)
            | IrOp::ListExtend(_, _)
            | IrOp::SetAdd(_, _)
            | IrOp::SetUpdate(_, _)
            | IrOp::DictSet(_, _, _)
            | IrOp::DictUpdate(_, _)
            | IrOp::SetItem(_, _, _)
            | IrOp::DelItem(_, _)
            | IrOp::SetAttr(_, _, _)
            | IrOp::DelAttr(_, _)
            | IrOp::ClearExc
            | IrOp::Raise(_)
            | IrOp::RaiseFrom(_, _)
            | IrOp::RaiseStatic { .. }
            | IrOp::FastPrint(_)
            | IrOp::PushHandledExc(_)
            | IrOp::PopHandledExc
            | IrOp::FrameSetLocal(_, _)
            | IrOp::AssertFail(_)
            | IrOp::GenSetState(_, _)
            | IrOp::GenStoreSlot(_, _, _)
            | IrOp::GenSuspend { .. }
            | IrOp::SumAddI64(_, _)
            | IrOp::SumAddDyn(_, _)
            | IrOp::BufStoreBool(_, _, _)
            | IrOp::BufStoreI64(_, _, _)
            | IrOp::BufStoreF64(_, _, _)
            | IrOp::BufStoreU8(_, _, _)
            | IrOp::BufStoreI32(_, _, _)
            | IrOp::BufStoreF32(_, _, _)
            | IrOp::PgoInit(_)
            | IrOp::PgoRecordParam { .. }
            | IrOp::PgoRecordBranch { .. }
            | IrOp::PgoRecordCall { .. }
    )
}

/// Pre-seeds literal immediates, direct parameter aliases, `Copy` aliases, compile-time folded
/// NaN-boxed constants (`BoxInt`/`BoxBool`/`BoxFloat`), and void-effect `None` results in RPO
/// order so every downstream consumer (including back-edge `phi` operands) substitutes constants
/// directly without emitting redundant `add i64 0, K` instructions or constant boxing diamonds.
fn preseed_immediates(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    val_tys: &FxHashMap<ValueId, IrType>,
) -> PreseededVals {
    let mut imm_vals: FxHashMap<ValueId, String> = FxHashMap::default();
    let mut const_ints: FxHashMap<ValueId, i64> = FxHashMap::default();
    let mut const_bools: FxHashMap<ValueId, bool> = FxHashMap::default();
    let mut const_floats: FxHashMap<ValueId, f64> = FxHashMap::default();
    let mut non_obj_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut defined_regs: FxHashSet<ValueId> = FxHashSet::default();
    let none_str = (PyVal::NONE.to_bits() as i64).to_string();

    for &bid in rpo {
        let bb = &ir_fn.blocks[bid.index()];
        for &(pv, _) in &bb.params {
            defined_regs.insert(pv);
        }
        for inst in &bb.insts {
            let res = inst.result;
            match &inst.op {
                IrOp::ConstInt(k) => {
                    imm_vals.insert(res, k.to_string());
                    const_ints.insert(res, *k);
                }
                IrOp::ConstFloat(f) => {
                    imm_vals.insert(res, format_f64_hex(*f));
                    const_floats.insert(res, *f);
                }
                IrOp::ConstBool(b) => {
                    imm_vals.insert(res, i8::from(*b).to_string());
                    const_bools.insert(res, *b);
                }
                IrOp::ConstNone => {
                    imm_vals.insert(res, none_str.clone());
                    non_obj_vals.insert(res);
                }
                IrOp::Param(idx) => {
                    if ir_fn.param_types.get(*idx as usize) == Some(&inst.ty) {
                        imm_vals.insert(res, format!("%arg_{idx}"));
                    } else {
                        defined_regs.insert(res);
                    }
                }
                IrOp::Copy(src) => {
                    if val_tys.get(src) == Some(&inst.ty) {
                        if let Some(imm) = imm_vals.get(src).cloned() {
                            imm_vals.insert(res, imm);
                        } else if defined_regs.contains(src) {
                            imm_vals.insert(res, format!("%v{}", src.0));
                        } else {
                            defined_regs.insert(res);
                        }
                        if let Some(&k) = const_ints.get(src) {
                            const_ints.insert(res, k);
                        }
                        if let Some(&b) = const_bools.get(src) {
                            const_bools.insert(res, b);
                        }
                        if let Some(&f) = const_floats.get(src) {
                            const_floats.insert(res, f);
                        }
                        if non_obj_vals.contains(src) {
                            non_obj_vals.insert(res);
                        }
                    } else {
                        defined_regs.insert(res);
                    }
                }
                IrOp::BoxInt(a) => {
                    if let Some(&k) = const_ints.get(a)
                        && let Some(pv) = PyVal::try_from_inline_int(k)
                    {
                        imm_vals.insert(res, (pv.to_bits() as i64).to_string());
                        non_obj_vals.insert(res);
                    } else {
                        defined_regs.insert(res);
                    }
                }
                IrOp::BoxBool(a) => {
                    if let Some(&b) = const_bools.get(a) {
                        imm_vals.insert(res, (PyVal::from_bool(b).to_bits() as i64).to_string());
                        non_obj_vals.insert(res);
                    } else {
                        defined_regs.insert(res);
                        non_obj_vals.insert(res);
                    }
                }
                IrOp::BoxFloat(a) => {
                    if let Some(&f) = const_floats.get(a) {
                        imm_vals.insert(res, (PyVal::from_float(f).to_bits() as i64).to_string());
                        non_obj_vals.insert(res);
                    } else {
                        defined_regs.insert(res);
                        non_obj_vals.insert(res);
                    }
                }
                op if is_void_none_op(op) => {
                    imm_vals.insert(res, none_str.clone());
                    non_obj_vals.insert(res);
                }
                _ => {
                    defined_regs.insert(res);
                }
            }
        }
    }

    PreseededVals {
        imm_vals,
        non_obj_vals,
    }
}

/// Forward must-dataflow analysis computing whether `%tb_cur_line == %tb_synced_line` is
/// guaranteed on entry to each reachable block. Because `check_exc` splits every statement into
/// multiple basic blocks on the same source line, propagating the must-synced state across block
/// boundaries eliminates duplicate same-line `tb_sync` diamonds with zero semantic change.
fn compute_tb_synced_in(
    ir_fn: &IrFunction,
    rpo: &[BlockId],
    live_setlines: &FxHashSet<ValueId>,
    nonzero_floats: &FxHashSet<ValueId>,
) -> FxHashMap<BlockId, bool> {
    let mut preds: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
    let rpo_set: FxHashSet<BlockId> = rpo.iter().copied().collect();
    for &bid in rpo {
        ir_fn.blocks[bid.index()].terminator.for_each_succ(|succ| {
            if rpo_set.contains(&succ) {
                preds.entry(succ).or_default().push(bid);
            }
        });
    }

    // Standard optimistic must-analysis initialization: `bb_0` starts unsynced (`false`),
    // all other reachable blocks start optimistic (`true`) and converge monotonically downward.
    let mut synced_in: FxHashMap<BlockId, bool> = FxHashMap::default();
    let mut synced_out: FxHashMap<BlockId, bool> = FxHashMap::default();
    for &bid in rpo {
        synced_in.insert(bid, bid != BlockId(0));
        synced_out.insert(bid, true);
    }

    loop {
        let mut changed = false;
        for &bid in rpo {
            let in_val = if bid == BlockId(0) {
                false
            } else if let Some(ps) = preds.get(&bid) {
                !ps.is_empty()
                    && ps
                        .iter()
                        .all(|p| synced_out.get(p).copied().unwrap_or(false))
            } else {
                false
            };
            if synced_in.get(&bid).copied() != Some(in_val) {
                synced_in.insert(bid, in_val);
                changed = true;
            }
            let mut cur = in_val;
            for inst in &ir_fn.blocks[bid.index()].insts {
                if matches!(inst.op, IrOp::SetLine(_)) {
                    if live_setlines.contains(&inst.result) {
                        cur = false;
                    }
                } else if !cur && op_can_observe_line(&inst.op, nonzero_floats) {
                    cur = true;
                }
            }
            if synced_out.get(&bid).copied() != Some(cur) {
                synced_out.insert(bid, cur);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    synced_in
}

impl ModuleEmitter {
    pub(crate) fn emit_function(
        &mut self,
        ir_fn: &IrFunction,
        ir_module: &IrModule,
        func_id_offset: u32,
    ) {
        let sym = self.fn_sym(ir_fn.id);
        let ret_ty = llvm_ty(ir_fn.return_type);
        let use_inner = Self::has_deopt_inner(ir_fn, ir_module);
        let body_sym = if use_inner {
            format!("{sym}_inner")
        } else {
            sym.clone()
        };
        let body_ret_ty = if use_inner {
            format!("{{ {ret_ty}, i1 }}")
        } else {
            ret_ty.to_owned()
        };
        let params: Vec<String> = ir_fn
            .param_types
            .iter()
            .enumerate()
            .map(|(i, &t)| format!("{} %arg_{i}", llvm_ty(t)))
            .collect();
        let disp_name = if ir_fn.id == ir_module.entry {
            "<module>"
        } else {
            ir_fn.name.split('$').next().unwrap_or(&ir_fn.name)
        };
        let decl_line = ir_fn.source_line.max(1);
        let sp_md = self.alloc_subprogram_md(disp_name, &body_sym, decl_line);
        let _ = writeln!(self.body, "; pyc-fn: {}", ir_fn.name);
        if let Some(sp) = sp_md {
            let _ = writeln!(
                self.body,
                "define internal {body_ret_ty} @{body_sym}({}) !dbg !{sp} {{\nentry:",
                params.join(", ")
            );
        } else {
            let _ = writeln!(
                self.body,
                "define internal {body_ret_ty} @{body_sym}({}) {{\nentry:",
                params.join(", ")
            );
        }

        // Track which local slots are actually still referenced after `mem2reg` SSA promotion.
        let mut used_locals: Vec<bool> = vec![false; ir_fn.locals.len()];
        for bb in &ir_fn.blocks {
            for inst in &bb.insts {
                match inst.op {
                    IrOp::LoadLocal(loc) | IrOp::StoreLocal(loc, _) => {
                        if let Some(slot) = used_locals.get_mut(loc.index()) {
                            *slot = true;
                        }
                    }
                    IrOp::PinBuffer { len_local, .. } => {
                        if let Some(slot) = used_locals.get_mut(len_local.index()) {
                            *slot = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        let rpo = reachable_rpo(ir_fn);
        let rpo_set: FxHashSet<BlockId> = rpo.iter().copied().collect();
        let rpo_pos: FxHashMap<BlockId, usize> =
            rpo.iter().enumerate().map(|(i, &b)| (b, i)).collect();

        // Build value type table across all reachable block params + instructions.
        let mut val_tys: FxHashMap<ValueId, IrType> = FxHashMap::default();
        for &bid in &rpo {
            let bb = &ir_fn.blocks[bid.index()];
            for &(pv, pty) in &bb.params {
                val_tys.insert(pv, pty);
            }
            for inst in &bb.insts {
                val_tys.insert(inst.result, inst.ty);
            }
        }

        let preseeded = preseed_immediates(ir_fn, &rpo, &val_tys);
        let imm_vals = &preseeded.imm_vals;
        let non_obj_vals = &preseeded.non_obj_vals;

        let nonzero_floats = pyc_ir::compute_nonzero_floats(ir_fn);
        let uses_dyn = ir_fn.return_type == IrType::Dyn
            || ir_fn.param_types.contains(&IrType::Dyn)
            || ir_fn
                .locals
                .iter()
                .enumerate()
                .any(|(i, l)| used_locals[i] && l.ty == IrType::Dyn)
            || rpo.iter().any(|&bid| {
                let bb = &ir_fn.blocks[bid.index()];
                bb.params.iter().any(|&(_, t)| t == IrType::Dyn)
                    || bb.insts.iter().any(|inst| {
                        let is_pure_self_rec = matches!(
                            inst.op,
                            IrOp::CallDirect { func, .. } if func == ir_fn.id && ir_fn.is_pure
                        );
                        if is_pure_self_rec {
                            return false;
                        }
                        if let IrOp::CallDirect { func, .. } = inst.op {
                            let tf = &ir_module.functions[func.index()];
                            if tf.global_name.is_some()
                                || (!ir_module.fast_i64
                                    && tf.is_pure
                                    && tf.deopt_fallback.is_some())
                            {
                                return true;
                            }
                        }
                        inst.ty == IrType::Dyn
                            && !matches!(
                                inst.op,
                                IrOp::SetLine(_)
                                    | IrOp::ConstNone
                                    | IrOp::StoreLocal(_, _)
                                    | IrOp::BufStoreBool(_, _, _)
                                    | IrOp::BufStoreI64(_, _, _)
                                    | IrOp::BufStoreF64(_, _, _)
                                    | IrOp::BufStoreU8(_, _, _)
                                    | IrOp::BufStoreI32(_, _, _)
                                    | IrOp::BufStoreF32(_, _, _)
                                    | IrOp::PgoInit(_)
                                    | IrOp::PgoRecordParam { .. }
                                    | IrOp::PgoRecordBranch { .. }
                                    | IrOp::PgoRecordCall { .. }
                            )
                    })
            });
        let simd_hints = self.compute_simd_hints(ir_fn, &rpo, &rpo_pos);
        let fn_can_raise = ir_fn.blocks.iter().any(|bb| {
            bb.insts.iter().any(|i| {
                matches!(
                    i.op,
                    IrOp::Raise(_)
                        | IrOp::RaiseFrom(_, _)
                        | IrOp::RaiseStatic { .. }
                        | IrOp::AssertFail(_)
                        | IrOp::CheckExc
                )
            })
        });
        let all_lines_live = ir_module.uses_tracing || ir_module.trace_enabled;
        let emit_tb = !ir_fn.is_specialized
            || fn_can_raise
            || all_lines_live
            || ir_module.uses_frame_introspection
            || ir_fn.frame_layout.is_some();
        let live_setlines = if emit_tb && !all_lines_live {
            compute_live_setlines(ir_fn, &nonzero_floats)
        } else {
            FxHashSet::default()
        };
        let (live_in, safe_drain_after) = if uses_dyn {
            pyc_ir::compute_dyn_liveness(ir_fn, &rpo, &val_tys)
        } else {
            (FxHashMap::default(), FxHashMap::default())
        };
        let backedge_may_alloc = if uses_dyn {
            let block_may_alloc: Vec<bool> = ir_fn
                .blocks
                .iter()
                .map(|bb| {
                    bb.insts.iter().any(|i| {
                        op_can_observe_line(&i.op, &nonzero_floats)
                            || matches!(
                                i.op,
                                IrOp::BoxInt(_)
                                    | IrOp::CheckedIntAdd(_, _)
                                    | IrOp::CheckedIntSub(_, _)
                                    | IrOp::CheckedIntMul(_, _)
                            )
                    })
                })
                .collect();
            pyc_ir::compute_backedge_loop_may_alloc(ir_fn, &rpo, &block_may_alloc)
        } else {
            FxHashSet::default()
        };

        // Pre-allocate only referenced local slots + reusable scratch stack arrays in `entry`!
        for (i, decl) in ir_fn.locals.iter().enumerate() {
            if !used_locals[i] {
                continue;
            }
            let lty = llvm_ty(decl.ty);
            let _ = writeln!(self.body, "  %loc_{i} = alloca {lty}, align 8");
            let init_val = default_llvm_val(decl.ty);
            let _ = writeln!(self.body, "  store {lty} {init_val}, ptr %loc_{i}, align 8");
        }
        let has_pin = ir_fn.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i.op, IrOp::PinBuffer { .. }))
        });
        if has_pin {
            self.body.push_str("  %pin_len_tmp = alloca i64, align 8\n");
        }
        let has_pic_preload = ir_fn.blocks.iter().any(|bb| {
            bb.insts.iter().any(|i| {
                matches!(i.op, IrOp::PicPreload(_))
                    || matches!(&i.op, IrOp::PicMethodId { preload_spec, .. } if !preload_spec.is_empty())
            })
        });
        if has_pic_preload {
            self.body
                .push_str("  %pic_preload = alloca [4 x i64], align 8\n");
        }
        let max_pack = compute_max_pack_len(ir_fn);
        if max_pack > 0 {
            let _ = writeln!(
                self.body,
                "  %pack_buf = alloca [{max_pack} x i64], align 8"
            );
        }

        let lazy_tb_line = emit_tb && !all_lines_live && !live_setlines.is_empty();
        if lazy_tb_line {
            let _ = writeln!(
                self.body,
                "  %tb_cur_line = alloca i32, align 4\n\
                 \x20 %tb_synced_line = alloca i32, align 4\n\
                 \x20 store i32 {decl_line}, ptr %tb_cur_line\n\
                 \x20 store i32 0, ptr %tb_synced_line"
            );
        }

        let tb_synced_in = if lazy_tb_line {
            compute_tb_synced_in(ir_fn, &rpo, &live_setlines, &nonzero_floats)
        } else {
            FxHashMap::default()
        };

        if emit_tb {
            let (fp, fl) = self.intern_bytes(ir_module.file_name.as_bytes());
            let (np, nl) = self.intern_bytes(disp_name.as_bytes());
            let _ = writeln!(
                self.body,
                "  call void @pyc_rt_tb_push(ptr {fp}, i64 {fl}, ptr {np}, i64 {nl}, i32 {}, i32 {})",
                decl_line,
                ir_fn.param_types.len()
            );
        }
        if uses_dyn {
            self.body.push_str("  call void @pyc_rt_frame_enter()\n");
        }

        let need_deopt = !ir_module.fast_i64
            && ir_fn.is_specialized
            && ir_fn.is_pure
            && ir_fn.deopt_fallback.is_some();

        let branch_wt_map: FxHashMap<BlockId, (u64, u64)> = ir_fn
            .branch_weights
            .iter()
            .map(|&(b, t, f)| (b, (t, f)))
            .collect();

        self.body.push_str("  br label %bb_0\n");

        let mut tmp_counter: u32 = 0;
        let mut need_dead_unreachable = false;
        let mut cur_line = decl_line;

        // Compute value use counts to fuse single-use `CallDirect -> Box*` (preserving exact BigInt fallback!).
        let mut use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
        for &bid in &rpo {
            let bb = &ir_fn.blocks[bid.index()];
            for inst in &bb.insts {
                inst.op.for_each_use(|u| {
                    *use_counts.entry(u).or_insert(0) += 1;
                });
            }
            bb.terminator.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }

        let ctx = InstEmitCtx {
            ir_fn,
            ir_module,
            func_id_offset,
            need_deopt,
            emit_tb,
            all_lines_live,
            live_setlines: &live_setlines,
            nonzero_floats: &nonzero_floats,
            val_tys: &val_tys,
            imm_vals,
            non_obj_vals,
            simd_hints: &simd_hints,
        };

        // Pass 1: emit each reachable block's instructions + terminator into its own buffer while
        // recording exact LLVM predecessor exit labels for every incoming `BasicBlock.params` edge.
        let saved_body = std::mem::take(&mut self.body);
        let mut emitted_blocks: Vec<(BlockId, String)> = Vec::with_capacity(rpo.len());
        let mut phi_incoming: FxHashMap<BlockId, Vec<(String, Vec<ValueId>)>> =
            FxHashMap::default();
        let mut trampolines = String::new();

        for (rpo_idx, &bid) in rpo.iter().enumerate() {
            let bb = &ir_fn.blocks[bid.index()];
            let drain_flags = safe_drain_after.get(&bid);
            self.body.clear();
            let mut block_line_synced = tb_synced_in.get(&bid).copied().unwrap_or(false);
            let mut last_was_drain = false;

            let mut inst_idx = 0usize;
            while inst_idx < bb.insts.len() {
                let inst = &bb.insts[inst_idx];
                if let IrOp::SetLine(ln) = inst.op {
                    if ln > 0 {
                        cur_line = ln;
                    }
                    if lazy_tb_line && live_setlines.contains(&inst.result) {
                        block_line_synced = false;
                    }
                } else if lazy_tb_line
                    && !block_line_synced
                    && op_can_observe_line(&inst.op, &nonzero_floats)
                {
                    let sync_before = self.body.len();
                    let sid = next_tmp(&mut tmp_counter);
                    let _ = writeln!(
                        self.body,
                        "  %tbl_cur_{sid} = load i32, ptr %tb_cur_line\n\
                         \x20 %tbl_syn_{sid} = load i32, ptr %tb_synced_line\n\
                         \x20 %tbl_ne_{sid} = icmp ne i32 %tbl_cur_{sid}, %tbl_syn_{sid}\n\
                         \x20 br i1 %tbl_ne_{sid}, label %tb_sync_do_{sid}, label %tb_sync_done_{sid}\n\
                         tb_sync_do_{sid}:\n\
                         \x20 store i32 %tbl_cur_{sid}, ptr %tb_synced_line\n\
                         \x20 call void @pyc_rt_tb_set_line(i32 %tbl_cur_{sid})\n\
                         \x20 br label %tb_sync_done_{sid}\n\
                         tb_sync_done_{sid}:"
                    );
                    if let Some(sp) = sp_md {
                        let loc = self.dbg_loc_md(sp, cur_line);
                        self.tag_body_with_dbg(sync_before, loc);
                    }
                    block_line_synced = true;
                }
                let before = self.body.len();
                // Fuse single-use `CallDirect` immediately followed by `BoxInt`/`BoxFloat`/`BoxBool`
                // so a BigInt deopt fallback returns full arbitrary-precision `PyVal` without truncation!
                if inst_idx + 1 < bb.insts.len()
                    && use_counts.get(&inst.result).copied().unwrap_or(0) == 1
                    && let IrOp::CallDirect { func, args } = &inst.op
                    && let Some(box_ty) = match bb.insts[inst_idx + 1].op {
                        IrOp::BoxInt(v) if v == inst.result => Some(IrType::Int64),
                        IrOp::BoxFloat(v) if v == inst.result => Some(IrType::Float64),
                        IrOp::BoxBool(v) if v == inst.result => Some(IrType::Bool),
                        _ => None,
                    }
                {
                    let boxed_res = format!("%v{}", bb.insts[inst_idx + 1].result.0);
                    self.emit_call_direct(
                        &boxed_res,
                        *func,
                        args,
                        inst.ty,
                        Some(box_ty),
                        &ctx,
                        &mut tmp_counter,
                    );
                    last_was_drain = false;
                    if let Some(sp) = sp_md {
                        let loc = self.dbg_loc_md(sp, cur_line);
                        self.tag_body_with_dbg(before, loc);
                    }
                    inst_idx += 2;
                    continue;
                }

                self.emit_inst(inst, &ctx, &mut tmp_counter);
                if op_may_alloc_temp(&inst.op) {
                    last_was_drain = false;
                }

                // Deterministic temporary cleanup at statement boundaries where zero Dyn SSA regs are live!
                if uses_dyn
                    && !last_was_drain
                    && drain_flags
                        .is_some_and(|flags| flags.get(inst_idx).copied().unwrap_or(false))
                {
                    let is_stmt_store = match &inst.op {
                        IrOp::StoreLocal(loc, _) => ir_fn.locals[loc.index()].ty == IrType::Dyn,
                        IrOp::StoreGlobal(_, _) | IrOp::DelGlobal(_) => true,
                        _ => false,
                    };
                    if is_stmt_store {
                        self.body.push_str("  call void @pyc_rt_drain_temps()\n");
                        last_was_drain = true;
                    }
                }
                if let Some(sp) = sp_md {
                    let loc = self.dbg_loc_md(sp, cur_line);
                    self.tag_body_with_dbg(before, loc);
                }
                inst_idx += 1;
            }

            // Determine the exact LLVM basic block label active right before the terminator
            // (instructions like BoxInt/IntAdd/CallDirect may have created internal sub-labels!).
            let exit_label = last_llvm_label(&self.body, bid);

            match &bb.terminator {
                Terminator::Jump(target, args) => {
                    let edge_carries_dyn =
                        args.iter().any(|&a| val_tys.get(&a) == Some(&IrType::Dyn));
                    let target_has_dyn_param = ir_fn
                        .blocks
                        .get(target.index())
                        .is_some_and(|tb| tb.params.iter().any(|&(_, t)| t == IrType::Dyn));
                    if uses_dyn
                        && !last_was_drain
                        && backedge_may_alloc.contains(&(bid, *target))
                        && !edge_carries_dyn
                        && !target_has_dyn_param
                        && rpo_pos.get(target).is_some_and(|&tp| tp <= rpo_idx)
                        && live_in.get(target).is_some_and(FxHashSet::is_empty)
                    {
                        self.body.push_str("  call void @pyc_rt_drain_temps()\n");
                    }
                    if rpo_set.contains(target) {
                        if !args.is_empty() {
                            phi_incoming
                                .entry(*target)
                                .or_default()
                                .push((exit_label, args.clone()));
                        }
                        if let Some(&lmd) = simd_hints.vec_backedges.get(&(bid, *target)) {
                            let _ = writeln!(
                                self.body,
                                "  br label %bb_{}, !llvm.loop !{lmd}",
                                target.0
                            );
                        } else {
                            let _ = writeln!(self.body, "  br label %bb_{}", target.0);
                        }
                    } else {
                        self.body.push_str("  unreachable\n");
                    }
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    let cv = fmt_val(*cond, IrType::Bool, &val_tys, imm_vals);
                    let t_id = next_tmp(&mut tmp_counter);
                    let _ = writeln!(self.body, "  %t{t_id} = icmp ne i8 {cv}, 0");

                    let need_tramp =
                        then_bb == else_bb && !then_args.is_empty() && then_args != else_args;
                    let tb = if !rpo_set.contains(then_bb) {
                        need_dead_unreachable = true;
                        "%dead_unreachable".to_owned()
                    } else if need_tramp {
                        let lbl = format!("br_t_{}_{t_id}", bid.0);
                        let _ = writeln!(trampolines, "{lbl}:\n  br label %bb_{}", then_bb.0);
                        phi_incoming
                            .entry(*then_bb)
                            .or_default()
                            .push((lbl.clone(), then_args.clone()));
                        format!("%{lbl}")
                    } else {
                        if !then_args.is_empty() {
                            phi_incoming
                                .entry(*then_bb)
                                .or_default()
                                .push((exit_label.clone(), then_args.clone()));
                        }
                        format!("%bb_{}", then_bb.0)
                    };
                    let eb = if !rpo_set.contains(else_bb) {
                        need_dead_unreachable = true;
                        "%dead_unreachable".to_owned()
                    } else if need_tramp {
                        let lbl = format!("br_e_{}_{t_id}", bid.0);
                        let _ = writeln!(trampolines, "{lbl}:\n  br label %bb_{}", else_bb.0);
                        phi_incoming
                            .entry(*else_bb)
                            .or_default()
                            .push((lbl.clone(), else_args.clone()));
                        format!("%{lbl}")
                    } else {
                        if !else_args.is_empty() {
                            phi_incoming
                                .entry(*else_bb)
                                .or_default()
                                .push((exit_label, else_args.clone()));
                        }
                        format!("%bb_{}", else_bb.0)
                    };
                    let loop_md = simd_hints
                        .vec_backedges
                        .get(&(bid, *then_bb))
                        .or_else(|| simd_hints.vec_backedges.get(&(bid, *else_bb)))
                        .copied();
                    match (branch_wt_map.get(&bid), loop_md) {
                        (Some(&(tw, fw)), Some(lmd)) => {
                            let md_id = self.alloc_prof_md(tw, fw);
                            let _ = writeln!(
                                self.body,
                                "  br i1 %t{t_id}, label {tb}, label {eb}, !prof !{md_id}, !llvm.loop !{lmd}"
                            );
                        }
                        (Some(&(tw, fw)), None) => {
                            let md_id = self.alloc_prof_md(tw, fw);
                            let _ = writeln!(
                                self.body,
                                "  br i1 %t{t_id}, label {tb}, label {eb}, !prof !{md_id}"
                            );
                        }
                        (None, Some(lmd)) => {
                            let _ = writeln!(
                                self.body,
                                "  br i1 %t{t_id}, label {tb}, label {eb}, !llvm.loop !{lmd}"
                            );
                        }
                        (None, None) => {
                            let _ = writeln!(self.body, "  br i1 %t{t_id}, label {tb}, label {eb}");
                        }
                    }
                }
                Terminator::Return(rv) => {
                    let v = fmt_val(*rv, ir_fn.return_type, &val_tys, imm_vals);
                    if emit_tb {
                        let ret_boxed = match ir_fn.return_type {
                            IrType::Dyn => v.clone(),
                            IrType::Int64 => {
                                let tid = next_tmp(&mut tmp_counter);
                                let _ = writeln!(
                                    self.body,
                                    "  %rb_{tid} = call i64 @pyc_rt_box_int(i64 {v})"
                                );
                                format!("%rb_{tid}")
                            }
                            IrType::Float64 => {
                                let tid = next_tmp(&mut tmp_counter);
                                let _ = writeln!(
                                    self.body,
                                    "  %rb_{tid} = call i64 @pyc_rt_box_float(double {v})"
                                );
                                format!("%rb_{tid}")
                            }
                            IrType::Bool => {
                                let tid = next_tmp(&mut tmp_counter);
                                let _ = writeln!(
                                    self.body,
                                    "  %rb_{tid} = call i64 @pyc_rt_box_bool(i8 {v})"
                                );
                                format!("%rb_{tid}")
                            }
                        };
                        let _ =
                            writeln!(self.body, "  call void @pyc_rt_tb_pop_ret(i64 {ret_boxed})");
                    }
                    if uses_dyn {
                        if ir_fn.return_type == IrType::Dyn && !non_obj_vals.contains(rv) {
                            let tid = next_tmp(&mut tmp_counter);
                            let _ = writeln!(
                                self.body,
                                "  %ri_m_{tid} = and i64 {v}, {NAN_TAG_MASK}\n\
                                 \x20 %ri_o_{tid} = icmp eq i64 %ri_m_{tid}, {NAN_TAG_OBJ}\n\
                                 \x20 br i1 %ri_o_{tid}, label %ri_do_{tid}, label %ri_ok_{tid}\n\
                                 ri_do_{tid}:\n\
                                 \x20 call void @pyc_rt_inc_ref(i64 {v})\n\
                                 \x20 br label %ri_ok_{tid}\n\
                                 ri_ok_{tid}:"
                            );
                        }
                        for (li, decl) in ir_fn.locals.iter().enumerate() {
                            if used_locals[li] && decl.ty == IrType::Dyn {
                                let tid = next_tmp(&mut tmp_counter);
                                let _ = writeln!(
                                    self.body,
                                    "  %rl_{tid} = load i64, ptr %loc_{li}, align 8\n\
                                     \x20 %rd_m_{tid} = and i64 %rl_{tid}, {NAN_TAG_MASK}\n\
                                     \x20 %rd_o_{tid} = icmp eq i64 %rd_m_{tid}, {NAN_TAG_OBJ}\n\
                                     \x20 br i1 %rd_o_{tid}, label %rd_do_{tid}, label %rd_ok_{tid}\n\
                                     rd_do_{tid}:\n\
                                     \x20 call void @pyc_rt_dec_ref(i64 %rl_{tid})\n\
                                     \x20 br label %rd_ok_{tid}\n\
                                     rd_ok_{tid}:"
                                );
                            }
                        }
                        let exit_v = if ir_fn.return_type == IrType::Dyn {
                            v.clone()
                        } else {
                            (PyVal::NONE.to_bits() as i64).to_string()
                        };
                        let _ = writeln!(self.body, "  call void @pyc_rt_frame_exit(i64 {exit_v})");
                    }
                    if use_inner {
                        let tid = next_tmp(&mut tmp_counter);
                        let _ = writeln!(
                            self.body,
                            "  %ri_{tid} = insertvalue {{ {ret_ty}, i1 }} {{ {ret_ty} undef, i1 false }}, {ret_ty} {v}, 0\n\
                             \x20 ret {{ {ret_ty}, i1 }} %ri_{tid}"
                        );
                    } else {
                        let _ = writeln!(self.body, "  ret {ret_ty} {v}");
                    }
                }
                Terminator::Unreachable => {
                    self.body.push_str("  unreachable\n");
                }
            }

            emitted_blocks.push((bid, std::mem::take(&mut self.body)));
        }

        // Pass 2: assemble blocks with native LLVM `phi` nodes at the top of each parameterized block.
        self.body = saved_body;
        for (bid, chunk) in emitted_blocks {
            let bb = &ir_fn.blocks[bid.index()];
            let _ = writeln!(self.body, "bb_{}:", bid.0);
            if !bb.params.is_empty() {
                let incoming = phi_incoming.get(&bid);
                for (pidx, &(pv, pty)) in bb.params.iter().enumerate() {
                    let lty = llvm_ty(pty);
                    let _ = write!(self.body, "  %v{} = phi {lty} ", pv.0);
                    if let Some(edges) = incoming {
                        for (eidx, (pred_lbl, args)) in edges.iter().enumerate() {
                            if eidx > 0 {
                                self.body.push_str(", ");
                            }
                            let arg_s = args
                                .get(pidx)
                                .map(|&a| fmt_val(a, pty, &val_tys, imm_vals))
                                .unwrap_or_else(|| default_llvm_val(pty));
                            let _ = write!(self.body, "[ {arg_s}, %{pred_lbl} ]");
                        }
                    }
                    self.body.push('\n');
                }
            }
            self.body.push_str(&chunk);
        }
        if !trampolines.is_empty() {
            self.body.push_str(&trampolines);
        }

        if need_dead_unreachable {
            self.body.push_str("dead_unreachable:\n  unreachable\n");
        }

        if need_deopt {
            self.body.push_str("deopt_bb:\n");
            if !use_inner {
                self.body.push_str("  call void @pyc_rt_signal_deopt()\n");
            }
            if uses_dyn {
                for (li, decl) in ir_fn.locals.iter().enumerate() {
                    if used_locals[li] && decl.ty == IrType::Dyn {
                        let tid = next_tmp(&mut tmp_counter);
                        let _ = writeln!(
                            self.body,
                            "  %dl_{tid} = load i64, ptr %loc_{li}, align 8\n\
                             \x20 call void @pyc_rt_dec_ref(i64 %dl_{tid})"
                        );
                    }
                }
                let none_bits = PyVal::NONE.to_bits() as i64;
                let _ = writeln!(self.body, "  call void @pyc_rt_frame_exit(i64 {none_bits})");
            }
            if emit_tb {
                self.body.push_str("  call void @pyc_rt_tb_pop()\n");
            }
            let dv = default_llvm_val(ir_fn.return_type);
            if use_inner {
                let _ = writeln!(
                    self.body,
                    "  ret {{ {ret_ty}, i1 }} {{ {ret_ty} {dv}, i1 true }}"
                );
            } else {
                let _ = writeln!(self.body, "  ret {ret_ty} {dv}");
            }
        }

        self.body.push_str("}\n\n");

        if use_inner {
            let call_args: Vec<String> = ir_fn
                .param_types
                .iter()
                .enumerate()
                .map(|(i, &t)| format!("{} %arg_{i}", llvm_ty(t)))
                .collect();
            let dv = default_llvm_val(ir_fn.return_type);
            let _ = writeln!(
                self.body,
                "define internal {ret_ty} @{sym}({}) {{\n\
                 entry:\n\
                 \x20 %wr_r = call {{ {ret_ty}, i1 }} @{body_sym}({})\n\
                 \x20 %wr_v = extractvalue {{ {ret_ty}, i1 }} %wr_r, 0\n\
                 \x20 %wr_o = extractvalue {{ {ret_ty}, i1 }} %wr_r, 1\n\
                 \x20 br i1 %wr_o, label %wr_deopt, label %wr_ok\n\
                 wr_ok:\n\
                 \x20 ret {ret_ty} %wr_v\n\
                 wr_deopt:\n\
                 \x20 call void @pyc_rt_signal_deopt()\n\
                 \x20 ret {ret_ty} {dv}\n\
                 }}\n",
                params.join(", "),
                call_args.join(", ")
            );
        }
    }
}
