//! Pinned buffer loads/stores, inline tag guards, PGO probes, and fused array buffer kernels.

use std::fmt::Write as _;

use pyc_ir::{IrInst, IrOp, IrType};
use pyc_rt::val::PyVal;

use crate::helpers::{format_f64_hex, next_tmp};

use super::{
    InstEmitCtx, ModuleEmitter, NAN_QNAN_MASK, NAN_TAG_BOOL, NAN_TAG_INT, NAN_TAG_MASK, NAN_TAG_OBJ,
};

impl ModuleEmitter {
    pub(super) fn emit_op_buffer(
        &mut self,
        inst: &IrInst,
        r: &str,
        ctx: &InstEmitCtx<'_>,
        tmp: &mut u32,
    ) {
        let simd_hints = ctx.simd_hints;
        match &inst.op {
            IrOp::PinBuffer {
                container,
                kind,
                writable,
                len_local,
            } => {
                let c = ctx.get(*container, IrType::Dyn);
                let w = i8::from(*writable);
                let id = next_tmp(tmp);
                let pin_id = inst.result.0;
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_pin_buffer(i64 {c}, i8 {kind}, i8 {w}, ptr %pin_len_tmp)\n\
                     \x20 %pin_p_{pin_id} = inttoptr i64 {r} to ptr\n\
                     \x20 %pl_{id} = load i64, ptr %pin_len_tmp, align 8\n\
                     \x20 store i64 %pl_{id}, ptr %loc_{}, align 8",
                    len_local.0
                );
            }
            IrOp::BufLoadBool(ptr, idx) => {
                let (p, i) = (ctx.get(*ptr, IrType::Int64), ctx.get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %blp_{id} = inttoptr i64 {p} to ptr");
                    format!("%blp_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %blg_{id} = getelementptr inbounds i8, ptr {base_ptr}, i64 {i}\n\
                     \x20 %blv_{id} = load i8, ptr %blg_{id}, align 1{alias_md}\n\
                     \x20 %blc_{id} = icmp ne i8 %blv_{id}, 0\n\
                     \x20 {r} = zext i1 %blc_{id} to i8"
                );
            }
            IrOp::BufLoadI64(ptr, idx) => {
                let (p, i) = (ctx.get(*ptr, IrType::Int64), ctx.get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bip_{id} = inttoptr i64 {p} to ptr");
                    format!("%bip_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %big_{id} = getelementptr inbounds i64, ptr {base_ptr}, i64 {i}\n\
                     \x20 {r} = load i64, ptr %big_{id}, align 8{alias_md}"
                );
            }
            IrOp::BufLoadF64(ptr, idx) => {
                let (p, i) = (ctx.get(*ptr, IrType::Int64), ctx.get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bfp_{id} = inttoptr i64 {p} to ptr");
                    format!("%bfp_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bfg_{id} = getelementptr inbounds double, ptr {base_ptr}, i64 {i}\n\
                     \x20 {r} = load double, ptr %bfg_{id}, align 8{alias_md}"
                );
            }
            IrOp::BufLoadU8(ptr, idx) => {
                let (p, i) = (ctx.get(*ptr, IrType::Int64), ctx.get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bup_{id} = inttoptr i64 {p} to ptr");
                    format!("%bup_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bug_{id} = getelementptr inbounds i8, ptr {base_ptr}, i64 {i}\n\
                     \x20 %buv_{id} = load i8, ptr %bug_{id}, align 1{alias_md}\n\
                     \x20 {r} = zext i8 %buv_{id} to i64"
                );
            }
            IrOp::BufLoadI32(ptr, idx) => {
                let (p, i) = (ctx.get(*ptr, IrType::Int64), ctx.get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bi32p_{id} = inttoptr i64 {p} to ptr");
                    format!("%bi32p_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bi32g_{id} = getelementptr inbounds i32, ptr {base_ptr}, i64 {i}\n\
                     \x20 %bi32v_{id} = load i32, ptr %bi32g_{id}, align 4{alias_md}\n\
                     \x20 {r} = sext i32 %bi32v_{id} to i64"
                );
            }
            IrOp::BufLoadF32(ptr, idx) => {
                let (p, i) = (ctx.get(*ptr, IrType::Int64), ctx.get(*idx, IrType::Int64));
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bf32p_{id} = inttoptr i64 {p} to ptr");
                    format!("%bf32p_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bf32g_{id} = getelementptr inbounds float, ptr {base_ptr}, i64 {i}\n\
                     \x20 %bf32v_{id} = load float, ptr %bf32g_{id}, align 4{alias_md}\n\
                     \x20 {r} = fpext float %bf32v_{id} to double"
                );
            }
            IrOp::BufStoreBool(ptr, idx, val) => {
                let (p, i, v) = (
                    ctx.get(*ptr, IrType::Int64),
                    ctx.get(*idx, IrType::Int64),
                    ctx.get(*val, IrType::Bool),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsp_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsp_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsg_{id} = getelementptr inbounds i8, ptr {base_ptr}, i64 {i}\n\
                     \x20 store i8 {v}, ptr %bsg_{id}, align 1{alias_md}"
                );
            }
            IrOp::BufStoreI64(ptr, idx, val) => {
                let (p, i, v) = (
                    ctx.get(*ptr, IrType::Int64),
                    ctx.get(*idx, IrType::Int64),
                    ctx.get(*val, IrType::Int64),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsip_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsip_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsig_{id} = getelementptr inbounds i64, ptr {base_ptr}, i64 {i}\n\
                     \x20 store i64 {v}, ptr %bsig_{id}, align 8{alias_md}"
                );
            }
            IrOp::BufStoreF64(ptr, idx, val) => {
                let (p, i, v) = (
                    ctx.get(*ptr, IrType::Int64),
                    ctx.get(*idx, IrType::Int64),
                    ctx.get(*val, IrType::Float64),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsfp_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsfp_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsfg_{id} = getelementptr inbounds double, ptr {base_ptr}, i64 {i}\n\
                     \x20 store double {v}, ptr %bsfg_{id}, align 8{alias_md}"
                );
            }
            IrOp::BufStoreU8(ptr, idx, val) => {
                let (p, i, v) = (
                    ctx.get(*ptr, IrType::Int64),
                    ctx.get(*idx, IrType::Int64),
                    ctx.get(*val, IrType::Int64),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsup_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsup_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsug_{id} = getelementptr inbounds i8, ptr {base_ptr}, i64 {i}\n\
                     \x20 %bsub_{id} = trunc i64 {v} to i8\n\
                     \x20 store i8 %bsub_{id}, ptr %bsug_{id}, align 1{alias_md}"
                );
            }
            IrOp::BufStoreI32(ptr, idx, val) => {
                let (p, i, v) = (
                    ctx.get(*ptr, IrType::Int64),
                    ctx.get(*idx, IrType::Int64),
                    ctx.get(*val, IrType::Int64),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsi32p_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsi32p_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsi32g_{id} = getelementptr inbounds i32, ptr {base_ptr}, i64 {i}\n\
                     \x20 %bsi32v_{id} = trunc i64 {v} to i32\n\
                     \x20 store i32 %bsi32v_{id}, ptr %bsi32g_{id}, align 4{alias_md}"
                );
            }
            IrOp::BufStoreF32(ptr, idx, val) => {
                let (p, i, v) = (
                    ctx.get(*ptr, IrType::Int64),
                    ctx.get(*idx, IrType::Int64),
                    ctx.get(*val, IrType::Float64),
                );
                let id = next_tmp(tmp);
                let alias_md = simd_hints
                    .ptr_alias_md
                    .get(ptr)
                    .map(String::as_str)
                    .unwrap_or("");
                let base_ptr = if simd_hints.pin_direct.contains(ptr) {
                    format!("%pin_p_{}", ptr.0)
                } else {
                    let _ = writeln!(self.body, "  %bsf32p_{id} = inttoptr i64 {p} to ptr");
                    format!("%bsf32p_{id}")
                };
                let _ = writeln!(
                    self.body,
                    "  %bsf32g_{id} = getelementptr inbounds float, ptr {base_ptr}, i64 {i}\n\
                     \x20 %bsf32v_{id} = fptrunc double {v} to float\n\
                     \x20 store float %bsf32v_{id}, ptr %bsf32g_{id}, align 4{alias_md}"
                );
            }

            // --- Inline Tag Guards & PGO Probes ---
            IrOp::IsInt(v) => {
                let x = ctx.get(*v, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ii_m_{id} = and i64 {x}, {NAN_TAG_MASK}\n\
                     \x20 %ii_c_{id} = icmp eq i64 %ii_m_{id}, {NAN_TAG_INT}\n\
                     \x20 {r} = zext i1 %ii_c_{id} to i8"
                );
            }
            IrOp::IsFloat(v) => {
                let x = ctx.get(*v, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %if_m_{id} = and i64 {x}, {NAN_QNAN_MASK}\n\
                     \x20 %if_c_{id} = icmp ne i64 %if_m_{id}, {NAN_QNAN_MASK}\n\
                     \x20 {r} = zext i1 %if_c_{id} to i8"
                );
            }
            IrOp::IsBool(v) => {
                let x = ctx.get(*v, IrType::Dyn);
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ib_m_{id} = and i64 {x}, {NAN_TAG_MASK}\n\
                     \x20 %ib_c_{id} = icmp eq i64 %ib_m_{id}, {NAN_TAG_BOOL}\n\
                     \x20 {r} = zext i1 %ib_c_{id} to i8"
                );
            }
            IrOp::ValEqBits(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Dyn), ctx.get(*b, IrType::Dyn));
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %ve_{id} = icmp eq i64 {x}, {y}\n  {r} = zext i1 %ve_{id} to i8"
                );
            }
            IrOp::PgoInit(path) => {
                let (p, l) = self.intern_bytes(path.as_bytes());
                let _ = writeln!(self.body, "  call void @pyc_rt_pgo_init(ptr {p}, i64 {l})");
            }
            IrOp::PgoRecordParam {
                fn_name,
                param_idx,
                val,
            } => {
                let (p, l) = self.intern_bytes(fn_name.as_bytes());
                let v = ctx.get(*val, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_pgo_record_param(ptr {p}, i64 {l}, i32 {param_idx}, i64 {v})"
                );
            }
            IrOp::PgoRecordBranch {
                fn_name,
                site_id,
                taken,
            } => {
                let (p, l) = self.intern_bytes(fn_name.as_bytes());
                let t = ctx.get(*taken, IrType::Bool);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_pgo_record_branch(ptr {p}, i64 {l}, i32 {site_id}, i8 {t})"
                );
            }
            IrOp::PgoRecordCall {
                fn_name,
                site_id,
                callee,
            } => {
                let (p, l) = self.intern_bytes(fn_name.as_bytes());
                let c = ctx.get(*callee, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_pgo_record_call(ptr {p}, i64 {l}, i32 {site_id}, i64 {c})"
                );
            }

            // --- Fused Buffer Allocations & Kernels ---
            IrOp::BufAllocF64(len) => {
                let n = ctx.get(*len, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_buf_alloc_f64(i64 {n})");
            }
            IrOp::BufAllocI64(len) => {
                let n = ctx.get(*len, IrType::Int64);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_buf_alloc_i64(i64 {n})");
            }
            IrOp::FusedDotF64(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Dyn), ctx.get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_fused_dot_f64(i64 {x}, i64 {y})"
                );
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
                let (va, vb, vc) = (
                    ctx.get(*a, IrType::Dyn),
                    ctx.get(*b, IrType::Dyn),
                    ctx.get(*c, IrType::Dyn),
                );
                let id = next_tmp(tmp);
                let hs0 = format_f64_hex(*s0);
                let hs1 = format_f64_hex(*s1);
                let hs2 = format_f64_hex(*s2);
                let hbias = format_f64_hex(*bias);
                let stop_bits = PyVal::STOP_ITER.to_bits() as i64;
                let _ = writeln!(
                    self.body,
                    "  br label %fb_chk_{id}\n\
                     fb_chk_{id}:\n\
                     \x20 %fb_m_{id} = and i64 {va}, {NAN_TAG_MASK}\n\
                     \x20 %fb_o_{id} = icmp eq i64 %fb_m_{id}, {NAN_TAG_OBJ}\n\
                     \x20 br i1 %fb_o_{id}, label %fb_call_{id}, label %fb_done_{id}\n\
                     fb_call_{id}:\n\
                     \x20 %fb_v_{id} = call i64 @pyc_rt_fused_buf_eval(i8 {op_tag}, i64 {va}, i64 {vb}, i64 {vc}, double {hs0}, double {hs1}, double {hs2}, double {hbias})\n\
                     \x20 br label %fb_done_{id}\n\
                     fb_done_{id}:\n\
                     \x20 {r} = phi i64 [ {stop_bits}, %fb_chk_{id} ], [ %fb_v_{id}, %fb_call_{id} ]"
                );
            }
            IrOp::FusedBufReduce { op_tag, a, b } => {
                let (va, vb) = (ctx.get(*a, IrType::Dyn), ctx.get(*b, IrType::Dyn));
                let id = next_tmp(tmp);
                let stop_bits = PyVal::STOP_ITER.to_bits() as i64;
                let _ = writeln!(
                    self.body,
                    "  br label %fr_chk_{id}\n\
                     fr_chk_{id}:\n\
                     \x20 %fr_m_{id} = and i64 {va}, {NAN_TAG_MASK}\n\
                     \x20 %fr_o_{id} = icmp eq i64 %fr_m_{id}, {NAN_TAG_OBJ}\n\
                     \x20 br i1 %fr_o_{id}, label %fr_call_{id}, label %fr_done_{id}\n\
                     fr_call_{id}:\n\
                     \x20 %fr_v_{id} = call i64 @pyc_rt_fused_buf_reduce(i8 {op_tag}, i64 {va}, i64 {vb})\n\
                     \x20 br label %fr_done_{id}\n\
                     fr_done_{id}:\n\
                     \x20 {r} = phi i64 [ {stop_bits}, %fr_chk_{id} ], [ %fr_v_{id}, %fr_call_{id} ]"
                );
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
                let (va, vb, vx, vy, vlim) = (
                    ctx.get(*a, IrType::Dyn),
                    ctx.get(*b, IrType::Dyn),
                    ctx.get(*x, IrType::Dyn),
                    ctx.get(*y, IrType::Dyn),
                    ctx.get(*limit, IrType::Int64),
                );
                let id = next_tmp(tmp);
                let hth = format_f64_hex(*thresh);
                let stop_bits = PyVal::STOP_ITER.to_bits() as i64;
                let _ = writeln!(
                    self.body,
                    "  br label %fw_chk_{id}\n\
                     fw_chk_{id}:\n\
                     \x20 %fw_m_{id} = and i64 {va}, {NAN_TAG_MASK}\n\
                     \x20 %fw_o_{id} = icmp eq i64 %fw_m_{id}, {NAN_TAG_OBJ}\n\
                     \x20 br i1 %fw_o_{id}, label %fw_call_{id}, label %fw_done_{id}\n\
                     fw_call_{id}:\n\
                     \x20 %fw_v_{id} = call i64 @pyc_rt_fused_buf_where(i8 {cmp_tag}, i64 {va}, i64 {vb}, i64 {vx}, i64 {vy}, double {hth}, i64 {vlim})\n\
                     \x20 br label %fw_done_{id}\n\
                     fw_done_{id}:\n\
                     \x20 {r} = phi i64 [ {stop_bits}, %fw_chk_{id} ], [ %fw_v_{id}, %fw_call_{id} ]"
                );
            }
            _ => {}
        }
    }
}
