//! Containers, slicing, iteration, classes, attributes, formatting, exceptions, generators, and coroutines.

use std::fmt::Write as _;
use std::sync::atomic::Ordering;

use pyc_ir::{IrInst, IrOp, IrType};
use pyc_rt::val::PyVal;

use crate::helpers::next_tmp;

use super::{InstEmitCtx, ModuleEmitter, NEXT_LLVM_IC_SLOT, NEXT_LLVM_SET_IC_SLOT};

impl ModuleEmitter {
    pub(super) fn emit_op_containers(
        &mut self,
        inst: &IrInst,
        r: &str,
        ctx: &InstEmitCtx<'_>,
        tmp: &mut u32,
    ) {
        let none_bits = PyVal::NONE.to_bits() as i64;
        match &inst.op {
            // --- Containers & Slicing ---
            IrOp::MakeList(vs) => {
                let vals: Vec<String> = vs.iter().map(|&v| ctx.get(v, IrType::Dyn)).collect();
                let (ptr, len) = self.emit_pack_u64(&vals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_list(ptr {ptr}, i32 {len})"
                );
            }
            IrOp::MakeTuple(vs) => {
                let vals: Vec<String> = vs.iter().map(|&v| ctx.get(v, IrType::Dyn)).collect();
                let (ptr, len) = self.emit_pack_u64(&vals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_tuple(ptr {ptr}, i32 {len})"
                );
            }
            IrOp::MakeSet(vs) => {
                let vals: Vec<String> = vs.iter().map(|&v| ctx.get(v, IrType::Dyn)).collect();
                let (ptr, len) = self.emit_pack_u64(&vals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_set(ptr {ptr}, i32 {len})"
                );
            }
            IrOp::MakeDict(pairs) => {
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_make_dict()");
                for &(k, v) in pairs {
                    let (kv, vv) = (ctx.get(k, IrType::Dyn), ctx.get(v, IrType::Dyn));
                    let _ = writeln!(
                        self.body,
                        "  call void @pyc_rt_dict_set(i64 {r}, i64 {kv}, i64 {vv})"
                    );
                }
            }
            IrOp::ListAppend(l, v) => {
                let (a, b) = (ctx.get(*l, IrType::Dyn), ctx.get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_list_append(i64 {a}, i64 {b})"
                );
            }
            IrOp::ListExtend(l, v) => {
                let (a, b) = (ctx.get(*l, IrType::Dyn), ctx.get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_list_extend(i64 {a}, i64 {b})"
                );
            }
            IrOp::SetAdd(s, v) => {
                let (a, b) = (ctx.get(*s, IrType::Dyn), ctx.get(*v, IrType::Dyn));
                let _ = writeln!(self.body, "  call void @pyc_rt_set_add(i64 {a}, i64 {b})");
            }
            IrOp::SetUpdate(s, v) => {
                let (a, b) = (ctx.get(*s, IrType::Dyn), ctx.get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_set_update(i64 {a}, i64 {b})"
                );
            }
            IrOp::DictSet(d, k, v) => {
                let (a, b, c) = (
                    ctx.get(*d, IrType::Dyn),
                    ctx.get(*k, IrType::Dyn),
                    ctx.get(*v, IrType::Dyn),
                );
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_dict_set(i64 {a}, i64 {b}, i64 {c})"
                );
            }
            IrOp::DictUpdate(d, v) => {
                let (a, b) = (ctx.get(*d, IrType::Dyn), ctx.get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_dict_update(i64 {a}, i64 {b})"
                );
            }
            IrOp::GetItem(a, i) => {
                let (x, y) = (ctx.get(*a, IrType::Dyn), ctx.get(*i, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_getitem(i64 {x}, i64 {y})"
                );
            }
            IrOp::SetItem(a, i, v) => {
                let (x, y, z) = (
                    ctx.get(*a, IrType::Dyn),
                    ctx.get(*i, IrType::Dyn),
                    ctx.get(*v, IrType::Dyn),
                );
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_setitem(i64 {x}, i64 {y}, i64 {z})"
                );
            }
            IrOp::DelItem(a, i) => {
                let (x, y) = (ctx.get(*a, IrType::Dyn), ctx.get(*i, IrType::Dyn));
                let _ = writeln!(self.body, "  call void @pyc_rt_delitem(i64 {x}, i64 {y})");
            }
            IrOp::MakeSlice(a, b, c) => {
                let (x, y, z) = (
                    ctx.get(*a, IrType::Dyn),
                    ctx.get(*b, IrType::Dyn),
                    ctx.get(*c, IrType::Dyn),
                );
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_slice(i64 {x}, i64 {y}, i64 {z})"
                );
            }
            IrOp::SeqLen(v) => {
                let x = ctx.get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_seq_len(i64 {x})");
            }
            IrOp::UnpackGet(v, idx) => {
                let x = ctx.get(*v, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_unpack_get(i64 {x}, i64 {idx})"
                );
            }
            IrOp::UnpackSlice(v, lo, hi) => {
                let x = ctx.get(*v, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_unpack_slice(i64 {x}, i64 {lo}, i64 {hi})"
                );
            }
            IrOp::IsSequence(v) => {
                let x = ctx.get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i8 @pyc_rt_is_sequence(i64 {x})");
            }
            IrOp::IsMapping(v) => {
                let x = ctx.get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i8 @pyc_rt_is_mapping(i64 {x})");
            }
            IrOp::GetIter(v) => {
                let x = ctx.get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_get_iter(i64 {x})");
            }
            IrOp::IterNext(v) => {
                let x = ctx.get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_iter_next(i64 {x})");
            }
            IrOp::ListIterNext(lst, idx) => {
                let l = ctx.get(*lst, IrType::Dyn);
                let i = ctx.get(*idx, IrType::Int64);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_list_iter_next(i64 {l}, i64 {i})"
                );
            }
            IrOp::IsStopIter(v) => {
                let x = ctx.get(*v, IrType::Dyn);
                let id = next_tmp(tmp);
                let stop_bits = PyVal::STOP_ITER.to_bits() as i64;
                let _ = writeln!(
                    self.body,
                    "  %si_{id} = icmp eq i64 {x}, {stop_bits}\n\
                     \x20 {r} = zext i1 %si_{id} to i8"
                );
            }

            // --- Classes & Attributes ---
            IrOp::PrepareClass {
                name,
                bases,
                keywords,
            } => {
                let id = next_tmp(tmp);
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let bvals: Vec<String> = bases.iter().map(|&v| ctx.get(v, IrType::Dyn)).collect();
                let bases_list = self.emit_make_list_tmp(&bvals, tmp);
                let _ = writeln!(self.body, "  %pc_kw_{id} = call i64 @pyc_rt_make_dict()");
                for (kn, kv) in keywords {
                    let kid = next_tmp(tmp);
                    let (kp, kl) = self.intern_bytes(kn.as_bytes());
                    let vv = ctx.get(*kv, IrType::Dyn);
                    let _ = writeln!(
                        self.body,
                        "  %pc_ks_{kid} = call i64 @pyc_rt_const_str(ptr {kp}, i64 {kl})\n\
                         \x20 call void @pyc_rt_dict_set(i64 %pc_kw_{id}, i64 %pc_ks_{kid}, i64 {vv})"
                    );
                }
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_prepare_class(ptr {np}, i64 {nl}, i64 {bases_list}, i64 %pc_kw_{id})"
                );
            }
            IrOp::MakeClass {
                name,
                bases,
                dict,
                keywords,
            } => {
                let id = next_tmp(tmp);
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let bvals: Vec<String> = bases.iter().map(|&v| ctx.get(v, IrType::Dyn)).collect();
                let bases_list = self.emit_make_list_tmp(&bvals, tmp);
                let dv = ctx.get(*dict, IrType::Dyn);
                let _ = writeln!(self.body, "  %mc_kw_{id} = call i64 @pyc_rt_make_dict()");
                for (kn, kv) in keywords {
                    let kid = next_tmp(tmp);
                    let (kp, kl) = self.intern_bytes(kn.as_bytes());
                    let vv = ctx.get(*kv, IrType::Dyn);
                    let _ = writeln!(
                        self.body,
                        "  %mc_ks_{kid} = call i64 @pyc_rt_const_str(ptr {kp}, i64 {kl})\n\
                         \x20 call void @pyc_rt_dict_set(i64 %mc_kw_{id}, i64 %mc_ks_{kid}, i64 {vv})"
                    );
                }
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_class(ptr {np}, i64 {nl}, i64 {bases_list}, i64 {dv}, i64 %mc_kw_{id})"
                );
            }
            IrOp::GetAttr(obj, name) => {
                let slot = NEXT_LLVM_IC_SLOT.fetch_add(1, Ordering::Relaxed);
                let o = ctx.get(*obj, IrType::Dyn);
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_getattr_ic(i64 {o}, ptr {np}, i64 {nl}, i32 {slot})"
                );
            }
            IrOp::SetAttr(obj, name, val) => {
                let slot = NEXT_LLVM_SET_IC_SLOT.fetch_add(1, Ordering::Relaxed);
                let (o, v) = (ctx.get(*obj, IrType::Dyn), ctx.get(*val, IrType::Dyn));
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_setattr_ic(i64 {o}, ptr {np}, i64 {nl}, i64 {v}, i32 {slot})"
                );
            }
            IrOp::DelAttr(obj, name) => {
                let o = ctx.get(*obj, IrType::Dyn);
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_delattr(i64 {o}, ptr {np}, i64 {nl})"
                );
            }

            // --- Formatting & Exceptions ---
            IrOp::FormatValue {
                value,
                conversion,
                spec,
            } => {
                let (v, sp) = (ctx.get(*value, IrType::Dyn), ctx.get(*spec, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_format_value(i64 {v}, i8 {conversion}, i64 {sp})"
                );
            }
            IrOp::StrConcat(parts) => {
                let vals: Vec<String> = parts.iter().map(|&v| ctx.get(v, IrType::Dyn)).collect();
                let (ptr, len) = self.emit_pack_u64(&vals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_str_concat(ptr {ptr}, i32 {len})"
                );
            }
            IrOp::CheckExc => {
                let _ = writeln!(self.body, "  {r} = call i8 @pyc_rt_check_exc()");
            }
            IrOp::GetExc => {
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_get_exc()");
            }
            IrOp::ClearExc => {
                self.body.push_str("  call void @pyc_rt_clear_exc()\n");
            }
            IrOp::Raise(opt) => {
                let (flag, val) = match opt {
                    Some(v) => (1i8, ctx.get(*v, IrType::Dyn)),
                    None => (0i8, none_bits.to_string()),
                };
                let _ = writeln!(self.body, "  call void @pyc_rt_raise(i8 {flag}, i64 {val})");
            }
            IrOp::RaiseFrom(exc, cause) => {
                let (e, c) = (ctx.get(*exc, IrType::Dyn), ctx.get(*cause, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_raise_from(i64 {e}, i64 {c})"
                );
            }
            IrOp::RaiseStatic { exc_type, msg } => {
                let (ep, el) = self.intern_bytes(exc_type.as_bytes());
                let (mp, ml) = self.intern_bytes(msg.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_raise_static(ptr {ep}, i64 {el}, ptr {mp}, i64 {ml})"
                );
            }
            IrOp::FastPrint(args) => {
                if args.len() == 1 {
                    let v = ctx.get(args[0], IrType::Dyn);
                    let _ = writeln!(self.body, "  call void @pyc_rt_print_one(i64 {v})");
                } else {
                    let vals: Vec<String> = args.iter().map(|&v| ctx.get(v, IrType::Dyn)).collect();
                    let (ptr, len) = self.emit_pack_u64(&vals, tmp);
                    let _ = writeln!(self.body, "  call void @pyc_rt_print(ptr {ptr}, i32 {len})");
                }
            }
            IrOp::PushHandledExc(exc) => {
                let e = ctx.get(*exc, IrType::Dyn);
                let _ = writeln!(self.body, "  call void @pyc_rt_push_handled_exc(i64 {e})");
            }
            IrOp::PopHandledExc => {
                self.body
                    .push_str("  call void @pyc_rt_pop_handled_exc()\n");
            }
            IrOp::FrameSetLocal(name, val) => {
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let vty = ctx.val_tys.get(val).copied().unwrap_or(IrType::Dyn);
                let raw = ctx.get(*val, vty);
                let boxed = match vty {
                    IrType::Dyn => raw,
                    IrType::Int64 => {
                        let id = next_tmp(tmp);
                        let _ = writeln!(
                            self.body,
                            "  %fsl_{id} = call i64 @pyc_rt_box_int(i64 {raw})"
                        );
                        format!("%fsl_{id}")
                    }
                    IrType::Float64 => {
                        let id = next_tmp(tmp);
                        let _ = writeln!(
                            self.body,
                            "  %fsl_{id} = call i64 @pyc_rt_box_float(double {raw})"
                        );
                        format!("%fsl_{id}")
                    }
                    IrType::Bool => {
                        let id = next_tmp(tmp);
                        let _ = writeln!(
                            self.body,
                            "  %fsl_{id} = call i64 @pyc_rt_box_bool(i8 {raw})"
                        );
                        format!("%fsl_{id}")
                    }
                };
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_frame_set_local(ptr {np}, i64 {nl}, i64 {boxed})"
                );
            }
            IrOp::ExcMatches(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Dyn), ctx.get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i8 @pyc_rt_exc_matches(i64 {x}, i64 {y})"
                );
            }
            IrOp::ExcGroupSplit(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Dyn), ctx.get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_exc_group_split(i64 {x}, i64 {y})"
                );
            }
            IrOp::AssertFail(opt) => {
                let (flag, val) = match opt {
                    Some(v) => (1i8, ctx.get(*v, IrType::Dyn)),
                    None => (0i8, none_bits.to_string()),
                };
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_assert_fail(i8 {flag}, i64 {val})"
                );
            }

            // --- Generators & Coroutines ---
            IrOp::MakeGenerator {
                resume_func,
                kind,
                name,
                num_slots,
                init_args,
            } => {
                let global_fid = resume_func.0.saturating_add(ctx.func_id_offset);
                let (np, nl) = self.intern_bytes(name.as_bytes());
                let vals: Vec<String> =
                    init_args.iter().map(|&a| ctx.get(a, IrType::Dyn)).collect();
                let (ap, al) = self.emit_pack_u64(&vals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_generator(i32 {global_fid}, i8 {kind}, ptr {np}, i64 {nl}, i32 {num_slots}, ptr {ap}, i32 {al})"
                );
            }
            IrOp::GenGetState(g) => {
                let gv = ctx.get(*g, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_gen_get_state(i64 {gv})"
                );
            }
            IrOp::GenSetState(g, st) => {
                let gv = ctx.get(*g, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_gen_set_state(i64 {gv}, i64 {st})"
                );
            }
            IrOp::GenLoadSlot(g, idx) => {
                let gv = ctx.get(*g, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_gen_load_slot(i64 {gv}, i32 {idx})"
                );
            }
            IrOp::GenStoreSlot(g, idx, v) => {
                let (gv, vv) = (ctx.get(*g, IrType::Dyn), ctx.get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_gen_store_slot(i64 {gv}, i32 {idx}, i64 {vv})"
                );
            }
            IrOp::GenFinish(g, v) => {
                let (gv, vv) = (ctx.get(*g, IrType::Dyn), ctx.get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_gen_finish(i64 {gv}, i64 {vv})"
                );
            }
            IrOp::SubIterSend(a, b) => {
                let (x, y) = (ctx.get(*a, IrType::Dyn), ctx.get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_subiter_send(i64 {x}, i64 {y})"
                );
            }
            IrOp::LastStopValue => {
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_last_stop_value()");
            }
            IrOp::GetAwaitable(v) => {
                let x = ctx.get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_get_awaitable(i64 {x})");
            }
            IrOp::GenSuspend { .. } => {
                // Void-effect marker; result is pre-seeded to `PyVal::NONE`.
            }
            _ => {}
        }
    }
}
