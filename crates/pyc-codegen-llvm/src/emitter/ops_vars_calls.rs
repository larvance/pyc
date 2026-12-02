//! Dynamic ops, variables/globals/imports/cells, function calls, deopt guards, and native FFI calls.

use std::fmt::Write as _;
use std::sync::atomic::Ordering;

use pyc_ir::{FuncId, IrFunction, IrInst, IrOp, IrType, NativeTy, ValueId};
use pyc_rt::val::PyVal;

use crate::helpers::{encode_binop, encode_cmp, encode_unaryop, llvm_ty, next_tmp};

use super::{InstEmitCtx, ModuleEmitter, NAN_TAG_MASK, NAN_TAG_OBJ, NEXT_LLVM_IC_SLOT};

impl ModuleEmitter {
    pub(super) fn emit_op_vars_calls(
        &mut self,
        inst: &IrInst,
        r: &str,
        ctx: &InstEmitCtx<'_>,
        tmp: &mut u32,
    ) {
        let none_bits = PyVal::NONE.to_bits() as i64;
        match &inst.op {
            // --- Dynamic Ops ---
            IrOp::DynBinOp(kind, a, b) => {
                let code = encode_binop(*kind);
                let (x, y) = (ctx.get(*a, IrType::Dyn), ctx.get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_dyn_binop(i8 {code}, i64 {x}, i64 {y})"
                );
            }
            IrOp::DynInplaceBinOp(kind, a, b) => {
                let code = encode_binop(*kind);
                let (x, y) = (ctx.get(*a, IrType::Dyn), ctx.get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_dyn_inplace_binop(i8 {code}, i64 {x}, i64 {y})"
                );
            }
            IrOp::DynUnaryOp(kind, a) => {
                let code = encode_unaryop(*kind);
                let x = ctx.get(*a, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_dyn_unaryop(i8 {code}, i64 {x})"
                );
            }
            IrOp::DynCmp(kind, a, b) => {
                let code = encode_cmp(*kind);
                let (x, y) = (ctx.get(*a, IrType::Dyn), ctx.get(*b, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_dyn_cmp(i8 {code}, i64 {x}, i64 {y})"
                );
            }
            IrOp::DynTruthy(a) => {
                let x = ctx.get(*a, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i8 @pyc_rt_dyn_truthy(i64 {x})");
            }

            // --- Locals, Globals, Imports, Cells ---
            IrOp::LoadLocal(loc) => {
                let lty = llvm_ty(ctx.ir_fn.locals[loc.index()].ty);
                let _ = writeln!(self.body, "  {r} = load {lty}, ptr %loc_{}, align 8", loc.0);
            }
            IrOp::StoreLocal(loc, v) => {
                let l_ir_ty = ctx.ir_fn.locals[loc.index()].ty;
                let lty = llvm_ty(l_ir_ty);
                let val = ctx.get(*v, l_ir_ty);
                if l_ir_ty == IrType::Dyn {
                    let id = next_tmp(tmp);
                    if ctx.non_obj_vals.contains(v) {
                        let _ = writeln!(
                            self.body,
                            "  %old_{id} = load i64, ptr %loc_{}, align 8\n\
                             \x20 %rc_om_{id} = and i64 %old_{id}, {NAN_TAG_MASK}\n\
                             \x20 %rc_oo_{id} = icmp eq i64 %rc_om_{id}, {NAN_TAG_OBJ}\n\
                             \x20 br i1 %rc_oo_{id}, label %rc_slow_{id}, label %rc_done_{id}\n\
                             rc_slow_{id}:\n\
                             \x20 call void @pyc_rt_store_local_rc(i64 %old_{id}, i64 {val})\n\
                             \x20 br label %rc_done_{id}\n\
                             rc_done_{id}:",
                            loc.0
                        );
                    } else {
                        let _ = writeln!(
                            self.body,
                            "  %old_{id} = load i64, ptr %loc_{}, align 8\n\
                             \x20 %rc_om_{id} = and i64 %old_{id}, {NAN_TAG_MASK}\n\
                             \x20 %rc_oo_{id} = icmp eq i64 %rc_om_{id}, {NAN_TAG_OBJ}\n\
                             \x20 %rc_nm_{id} = and i64 {val}, {NAN_TAG_MASK}\n\
                             \x20 %rc_no_{id} = icmp eq i64 %rc_nm_{id}, {NAN_TAG_OBJ}\n\
                             \x20 %rc_need_{id} = or i1 %rc_oo_{id}, %rc_no_{id}\n\
                             \x20 br i1 %rc_need_{id}, label %rc_slow_{id}, label %rc_done_{id}\n\
                             rc_slow_{id}:\n\
                             \x20 call void @pyc_rt_store_local_rc(i64 %old_{id}, i64 {val})\n\
                             \x20 br label %rc_done_{id}\n\
                             rc_done_{id}:",
                            loc.0
                        );
                    }
                }
                let _ = writeln!(
                    self.body,
                    "  store {lty} {val}, ptr %loc_{}, align 8",
                    loc.0
                );
            }
            IrOp::LoadGlobal(name) => {
                let (p, l) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_load_global(ptr {p}, i64 {l})"
                );
            }
            IrOp::StoreGlobal(name, v) => {
                let (p, l) = self.intern_bytes(name.as_bytes());
                let val = ctx.get(*v, IrType::Dyn);
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_store_global(ptr {p}, i64 {l}, i64 {val})"
                );
            }
            IrOp::DelGlobal(name) => {
                let (p, l) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_del_global(ptr {p}, i64 {l})"
                );
            }
            IrOp::ImportModule(name) => {
                let (p, l) = self.intern_bytes(name.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_import_module(ptr {p}, i64 {l})"
                );
            }
            IrOp::ImportFromAttr(mv, attr) => {
                let m = ctx.get(*mv, IrType::Dyn);
                let (p, l) = self.intern_bytes(attr.as_bytes());
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_import_from_attr(i64 {m}, ptr {p}, i64 {l})"
                );
            }
            IrOp::ImportStar(mv) => {
                let m = ctx.get(*mv, IrType::Dyn);
                let _ = writeln!(self.body, "  call void @pyc_rt_import_star(i64 {m})");
            }
            IrOp::MakeCell(v) => {
                let val = ctx.get(*v, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_make_cell(i64 {val})");
            }
            IrOp::LoadCell(c) => {
                let cell = ctx.get(*c, IrType::Dyn);
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_load_cell(i64 {cell})");
            }
            IrOp::StoreCell(c, v) => {
                let (cell, val) = (ctx.get(*c, IrType::Dyn), ctx.get(*v, IrType::Dyn));
                let _ = writeln!(
                    self.body,
                    "  call void @pyc_rt_store_cell(i64 {cell}, i64 {val})"
                );
            }
            IrOp::LoadClosureEnv(idx) => {
                let _ = writeln!(self.body, "  {r} = call i64 @pyc_rt_load_env(i32 {idx})");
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
                let id = next_tmp(tmp);
                let global_fid = func.0.saturating_add(ctx.func_id_offset);
                let (np, nl) = self.intern_bytes(name.as_bytes());

                let cap_vals: Vec<String> =
                    captures.iter().map(|&v| ctx.get(v, IrType::Dyn)).collect();
                let caps_list = self.emit_make_list_tmp(&cap_vals, tmp);

                let def_vals: Vec<String> =
                    defaults.iter().map(|&v| ctx.get(v, IrType::Dyn)).collect();
                let defs_list = self.emit_make_list_tmp(&def_vals, tmp);

                let _ = writeln!(self.body, "  %mf_kw_{id} = call i64 @pyc_rt_make_dict()");
                for (kname, kv) in kw_defaults {
                    let kid = next_tmp(tmp);
                    let (kp, kl) = self.intern_bytes(kname.as_bytes());
                    let vv = ctx.get(*kv, IrType::Dyn);
                    let _ = writeln!(
                        self.body,
                        "  %mf_ks_{kid} = call i64 @pyc_rt_const_str(ptr {kp}, i64 {kl})\n\
                         \x20 call void @pyc_rt_dict_set(i64 %mf_kw_{id}, i64 %mf_ks_{kid}, i64 {vv})"
                    );
                }

                let mut pn_vals = Vec::with_capacity(param_names.len());
                for pn in param_names {
                    let pid = next_tmp(tmp);
                    let (pp, pl) = self.intern_bytes(pn.as_bytes());
                    let _ = writeln!(
                        self.body,
                        "  %mf_ps_{pid} = call i64 @pyc_rt_const_str(ptr {pp}, i64 {pl})"
                    );
                    pn_vals.push(format!("%mf_ps_{pid}"));
                }
                let pnames_list = self.emit_make_list_tmp(&pn_vals, tmp);
                let flags = u32::from(*has_vararg) | (u32::from(*has_kwarg) << 1);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_make_func(i32 {global_fid}, ptr {np}, i64 {nl}, i64 {caps_list}, i64 {defs_list}, i64 %mf_kw_{id}, i64 {pnames_list}, i32 {kwonly_count}, i32 {flags})"
                );
            }

            // --- Calls & Inline Caches ---
            IrOp::CallDirect { func, args } => {
                self.emit_call_direct(r, *func, args, inst.ty, None, ctx, tmp);
            }
            IrOp::CallDyn {
                callee,
                args,
                kw_names,
                kw_vals,
            } => {
                let c = ctx.get(*callee, IrType::Dyn);
                let avals: Vec<String> = args.iter().map(|&a| ctx.get(a, IrType::Dyn)).collect();
                if kw_names.is_empty() {
                    let (ptr, len) = self.emit_pack_u64(&avals, tmp);
                    let _ = writeln!(
                        self.body,
                        "  {r} = call i64 @pyc_rt_call_dyn(i64 {c}, ptr {ptr}, i32 {len})"
                    );
                } else {
                    let id = next_tmp(tmp);
                    let args_list = self.emit_make_list_tmp(&avals, tmp);
                    let _ = writeln!(self.body, "  %cd_kw_{id} = call i64 @pyc_rt_make_dict()");
                    for (kn, &kv) in kw_names.iter().zip(kw_vals.iter()) {
                        let kid = next_tmp(tmp);
                        let (kp, kl) = self.intern_bytes(kn.as_bytes());
                        let vv = ctx.get(kv, IrType::Dyn);
                        let _ = writeln!(
                            self.body,
                            "  %cd_ks_{kid} = call i64 @pyc_rt_const_str(ptr {kp}, i64 {kl})\n\
                             \x20 call void @pyc_rt_dict_set(i64 %cd_kw_{id}, i64 %cd_ks_{kid}, i64 {vv})"
                        );
                    }
                    let _ = writeln!(
                        self.body,
                        "  {r} = call i64 @pyc_rt_call_dyn_ex(i64 {c}, i64 {args_list}, i64 %cd_kw_{id})"
                    );
                }
            }
            IrOp::CallDynEx {
                callee,
                args_list,
                kwargs_dict,
            } => {
                let (c, a, k) = (
                    ctx.get(*callee, IrType::Dyn),
                    ctx.get(*args_list, IrType::Dyn),
                    ctx.get(*kwargs_dict, IrType::Dyn),
                );
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_call_dyn_ex(i64 {c}, i64 {a}, i64 {k})"
                );
            }
            IrOp::CallMethod {
                obj,
                attr,
                args,
                ic_slot,
            } => {
                let slot = if *ic_slot != 0 {
                    *ic_slot
                } else {
                    NEXT_LLVM_IC_SLOT.fetch_add(1, Ordering::Relaxed)
                };
                let o = ctx.get(*obj, IrType::Dyn);
                let (np, nl) = self.intern_bytes(attr.as_bytes());
                let avals: Vec<String> = args.iter().map(|&a| ctx.get(a, IrType::Dyn)).collect();
                let (ptr, len) = self.emit_pack_u64(&avals, tmp);
                let _ = writeln!(
                    self.body,
                    "  {r} = call i64 @pyc_rt_call_method_ic(i64 {o}, ptr {np}, i64 {nl}, ptr {ptr}, i32 {len}, i32 {slot})"
                );
            }
            IrOp::PicMethodId {
                obj,
                attr,
                ic_slot,
                preload_spec,
            } => {
                let slot = if *ic_slot != 0 {
                    *ic_slot
                } else {
                    NEXT_LLVM_IC_SLOT.fetch_add(1, Ordering::Relaxed)
                };
                let o = ctx.get(*obj, IrType::Dyn);
                let (np, nl) = self.intern_bytes(attr.as_bytes());
                if preload_spec.is_empty() {
                    let _ = writeln!(
                        self.body,
                        "  {r} = call i64 @pyc_rt_pic_method_func_id(i64 {o}, ptr {np}, i64 {nl}, i32 {slot})"
                    );
                } else {
                    let (sp, sl) = self.intern_bytes(preload_spec.as_bytes());
                    let _ = writeln!(
                        self.body,
                        "  {r} = call i64 @pyc_rt_pic_method_attrs(i64 {o}, ptr {np}, i64 {nl}, i32 {slot}, ptr {sp}, i64 {sl}, ptr %pic_preload)"
                    );
                }
            }
            IrOp::PicPreload(k) => {
                let id = next_tmp(tmp);
                let _ = writeln!(
                    self.body,
                    "  %pp_{id} = getelementptr inbounds [4 x i64], ptr %pic_preload, i64 0, i64 {k}\n\
                     \x20 {r} = load i64, ptr %pp_{id}, align 8"
                );
            }
            IrOp::CallNative {
                lib,
                sym,
                params,
                ret,
                args,
            } => {
                self.emit_call_native(r, lib, sym, params, *ret, args, none_bits, ctx, tmp);
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_call_native(
        &mut self,
        r: &str,
        lib: &str,
        sym: &str,
        params: &[NativeTy],
        ret: NativeTy,
        args: &[ValueId],
        none_bits: i64,
        ctx: &InstEmitCtx<'_>,
        tmp: &mut u32,
    ) {
        let id = next_tmp(tmp);
        let nty = |t: NativeTy| -> &'static str {
            match t {
                NativeTy::Bool | NativeTy::I8 | NativeTy::U8 => "i8",
                NativeTy::I16 | NativeTy::U16 => "i16",
                NativeTy::I32 | NativeTy::U32 => "i32",
                NativeTy::F32 => "float",
                NativeTy::F64 => "double",
                _ => "i64",
            }
        };
        let mut need_exc_check = false;
        let mut typed_args: Vec<String> = Vec::with_capacity(args.len());
        for (i, &a) in args.iter().enumerate() {
            let pty = params.get(i).copied().unwrap_or(NativeTy::I64);
            let aty = ctx.val_tys.get(&a).copied().unwrap_or(IrType::Dyn);
            let raw = ctx.get(a, aty);
            let emit_boxed = |body: &mut String| -> String {
                match aty {
                    IrType::Dyn => raw.clone(),
                    IrType::Int64 => {
                        let _ =
                            writeln!(body, "  %nb_{id}_{i} = call i64 @pyc_rt_box_int(i64 {raw})");
                        format!("%nb_{id}_{i}")
                    }
                    IrType::Float64 => {
                        let _ = writeln!(
                            body,
                            "  %nb_{id}_{i} = call i64 @pyc_rt_box_float(double {raw})"
                        );
                        format!("%nb_{id}_{i}")
                    }
                    _ => {
                        let _ =
                            writeln!(body, "  %nb_{id}_{i} = call i64 @pyc_rt_box_bool(i8 {raw})");
                        format!("%nb_{id}_{i}")
                    }
                }
            };
            if pty.is_int_class() {
                let wide = match aty {
                    IrType::Int64 => raw.clone(),
                    IrType::Bool => {
                        let _ = writeln!(self.body, "  %nw_{id}_{i} = zext i8 {raw} to i64");
                        format!("%nw_{id}_{i}")
                    }
                    _ => {
                        need_exc_check = true;
                        let boxed = emit_boxed(&mut self.body);
                        let _ = writeln!(
                            self.body,
                            "  %nw_{id}_{i} = call i64 @pyc_rt_native_arg_i64(i64 {boxed})"
                        );
                        format!("%nw_{id}_{i}")
                    }
                };
                match pty {
                    NativeTy::Bool => {
                        let _ = writeln!(
                            self.body,
                            "  %nc_{id}_{i} = icmp ne i64 {wide}, 0\n  %na_{id}_{i} = zext i1 %nc_{id}_{i} to i8"
                        );
                        typed_args.push(format!("i8 zeroext %na_{id}_{i}"));
                    }
                    NativeTy::I8 | NativeTy::U8 => {
                        let _ = writeln!(self.body, "  %na_{id}_{i} = trunc i64 {wide} to i8");
                        let attr = if pty == NativeTy::I8 {
                            "signext"
                        } else {
                            "zeroext"
                        };
                        typed_args.push(format!("i8 {attr} %na_{id}_{i}"));
                    }
                    NativeTy::I16 | NativeTy::U16 => {
                        let _ = writeln!(self.body, "  %na_{id}_{i} = trunc i64 {wide} to i16");
                        let attr = if pty == NativeTy::I16 {
                            "signext"
                        } else {
                            "zeroext"
                        };
                        typed_args.push(format!("i16 {attr} %na_{id}_{i}"));
                    }
                    NativeTy::I32 | NativeTy::U32 => {
                        let _ = writeln!(self.body, "  %na_{id}_{i} = trunc i64 {wide} to i32");
                        typed_args.push(format!("i32 %na_{id}_{i}"));
                    }
                    _ => typed_args.push(format!("i64 {wide}")),
                }
            } else if matches!(pty, NativeTy::F32 | NativeTy::F64) {
                let wide = match aty {
                    IrType::Float64 => raw.clone(),
                    IrType::Int64 => {
                        let _ = writeln!(self.body, "  %nw_{id}_{i} = sitofp i64 {raw} to double");
                        format!("%nw_{id}_{i}")
                    }
                    _ => {
                        need_exc_check = true;
                        let boxed = emit_boxed(&mut self.body);
                        let _ = writeln!(
                            self.body,
                            "  %nw_{id}_{i} = call double @pyc_rt_native_arg_f64(i64 {boxed})"
                        );
                        format!("%nw_{id}_{i}")
                    }
                };
                if pty == NativeTy::F32 {
                    let _ = writeln!(self.body, "  %na_{id}_{i} = fptrunc double {wide} to float");
                    typed_args.push(format!("float %na_{id}_{i}"));
                } else {
                    typed_args.push(format!("double {wide}"));
                }
            } else {
                need_exc_check = true;
                let boxed = emit_boxed(&mut self.body);
                let _ = writeln!(
                    self.body,
                    "  %na_{id}_{i} = call i64 @pyc_rt_native_arg_ptr(i64 {boxed}, i32 {})",
                    pty.code()
                );
                typed_args.push(format!("i64 %na_{id}_{i}"));
            }
        }

        let res_llty = match ret.result_ir_type() {
            IrType::Float64 => "double",
            IrType::Bool => "i8",
            _ => "i64",
        };
        let zero_res = match res_llty {
            "double" => "0.0".to_owned(),
            "i8" => "0".to_owned(),
            _ => none_bits.to_string(),
        };
        let slot = self.native_slot_sym(lib, sym);
        let (lp, ll) = self.intern_bytes(lib.as_bytes());
        let (sp, sl) = self.intern_bytes(sym.as_bytes());
        if need_exc_check {
            let _ = writeln!(
                self.body,
                "  %nx_{id} = call i8 @pyc_rt_check_exc()\n  %nxc_{id} = icmp ne i8 %nx_{id}, 0\n  br i1 %nxc_{id}, label %nat_skip_{id}, label %nat_call_{id}\nnat_call_{id}:"
            );
        } else {
            let _ = writeln!(self.body, "  br label %nat_call_{id}\nnat_call_{id}:");
        }
        let _ = writeln!(
            self.body,
            "  %nfp0_{id} = load i64, ptr {slot}, align 8\n  %nfpz_{id} = icmp eq i64 %nfp0_{id}, 0\n  br i1 %nfpz_{id}, label %nat_resolve_{id}, label %nat_have_{id}\nnat_resolve_{id}:\n  %nfp1_{id} = call i64 @pyc_rt_native_resolve(ptr {lp}, i64 {ll}, ptr {sp}, i64 {sl})\n  store i64 %nfp1_{id}, ptr {slot}, align 8\n  %nfp1z_{id} = icmp eq i64 %nfp1_{id}, 0\n  br i1 %nfp1z_{id}, label %nat_skip_{id}, label %nat_have_{id}\nnat_have_{id}:\n  %nfp_{id} = load i64, ptr {slot}, align 8\n  %nfpp_{id} = inttoptr i64 %nfp_{id} to ptr"
        );
        let call_ret_ty = match ret {
            NativeTy::Void => "void",
            NativeTy::CStr | NativeTy::Ptr => "i64",
            other => nty(other),
        };
        let arg_list = typed_args.join(", ");
        let (nres, has_val) = if ret == NativeTy::Void {
            let _ = writeln!(self.body, "  call void %nfpp_{id}({arg_list})");
            (none_bits.to_string(), false)
        } else {
            let _ = writeln!(
                self.body,
                "  %nraw_{id} = call {call_ret_ty} %nfpp_{id}({arg_list})"
            );
            (format!("%nraw_{id}"), true)
        };
        let conv = if !has_val {
            none_bits.to_string()
        } else {
            match ret {
                NativeTy::Bool => {
                    let _ = writeln!(
                        self.body,
                        "  %nrz_{id} = icmp ne i8 {nres}, 0\n  %nrv_{id} = zext i1 %nrz_{id} to i8"
                    );
                    format!("%nrv_{id}")
                }
                NativeTy::I8 | NativeTy::I16 | NativeTy::I32 => {
                    let _ = writeln!(self.body, "  %nrv_{id} = sext {call_ret_ty} {nres} to i64");
                    format!("%nrv_{id}")
                }
                NativeTy::U8 | NativeTy::U16 | NativeTy::U32 => {
                    let _ = writeln!(self.body, "  %nrv_{id} = zext {call_ret_ty} {nres} to i64");
                    format!("%nrv_{id}")
                }
                NativeTy::F32 => {
                    let _ = writeln!(self.body, "  %nrv_{id} = fpext float {nres} to double");
                    format!("%nrv_{id}")
                }
                NativeTy::CStr => {
                    let _ = writeln!(
                        self.body,
                        "  %nrv_{id} = call i64 @pyc_rt_native_ret_cstr(i64 {nres})"
                    );
                    format!("%nrv_{id}")
                }
                _ => nres,
            }
        };
        let _ = writeln!(
            self.body,
            "  br label %nat_merge_{id}\nnat_skip_{id}:\n  br label %nat_merge_{id}\nnat_merge_{id}:\n  {r} = phi {res_llty} [ {conv}, %nat_have_{id} ], [ {zero_res}, %nat_skip_{id} ]"
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_call_direct(
        &mut self,
        res_name: &str,
        target: FuncId,
        args: &[ValueId],
        result_ty: IrType,
        fused_box: Option<IrType>,
        ctx: &InstEmitCtx<'_>,
        tmp: &mut u32,
    ) {
        let callee = &ctx.ir_module.functions[target.index()];
        let sym = self.fn_sym(target);
        let ret_ty = llvm_ty(callee.return_type);
        let out_ir_ty = if fused_box.is_some() {
            IrType::Dyn
        } else {
            result_ty
        };
        let out_llvm_ty = llvm_ty(out_ir_ty);
        let mut typed_args = Vec::with_capacity(args.len());
        for (i, &a) in args.iter().enumerate() {
            let pty = callee.param_types.get(i).copied().unwrap_or(IrType::Dyn);
            let av = ctx.get(a, pty);
            typed_args.push(format!("{} {av}", llvm_ty(pty)));
        }

        // Pure self-recursive calls skip redundant `pyc_rt_global_fn_epoch()`.
        let is_pure_self_rec = target == ctx.ir_fn.id && ctx.ir_fn.is_pure;
        let needs_epoch_guard = callee.global_name.is_some() && !is_pure_self_rec;
        let callee_has_inner = Self::has_deopt_inner(callee, ctx.ir_module);
        let callee_can_deopt = !ctx.ir_module.fast_i64
            && callee.is_specialized
            && callee.is_pure
            && callee.deopt_fallback.is_some();

        let id = next_tmp(tmp);

        // Fast path: direct pure self-recursive call inside `$inner` — ZERO FFI calls!
        if callee_has_inner && is_pure_self_rec && ctx.need_deopt && fused_box.is_none() {
            let _ = writeln!(
                self.body,
                "  %sr_{id} = call {{ {ret_ty}, i1 }} @{sym}_inner({})\n\
                 \x20 {res_name} = extractvalue {{ {ret_ty}, i1 }} %sr_{id}, 0\n\
                 \x20 %sr_ov_{id} = extractvalue {{ {ret_ty}, i1 }} %sr_{id}, 1\n\
                 \x20 br i1 %sr_ov_{id}, label %deopt_bb, label %sr_ok_{id}\n\
                 sr_ok_{id}:",
                typed_args.join(", ")
            );
            return;
        }

        if !needs_epoch_guard && !callee_can_deopt {
            if let Some(bty) = fused_box {
                let _ = writeln!(
                    self.body,
                    "  %cd_raw_{id} = call {ret_ty} @{sym}({})",
                    typed_args.join(", ")
                );
                let bv = self.emit_box_for_slow(bty, &format!("%cd_raw_{id}"), tmp);
                let _ = writeln!(self.body, "  {res_name} = add i64 {bv}, 0");
            } else {
                let _ = writeln!(
                    self.body,
                    "  {res_name} = call {ret_ty} @{sym}({})",
                    typed_args.join(", ")
                );
            }
            return;
        }

        let emit_fast_inner_or_call =
            |this: &mut Self, id: u32, tmp: &mut u32| -> (String, Option<String>) {
                let _ = tmp;
                if callee_has_inner {
                    let _ = writeln!(
                        this.body,
                        "  %cd_ir_{id} = call {{ {ret_ty}, i1 }} @{sym}_inner({})\n\
                         \x20 %cd_fv_{id} = extractvalue {{ {ret_ty}, i1 }} %cd_ir_{id}, 0\n\
                         \x20 %cd_ov_{id} = extractvalue {{ {ret_ty}, i1 }} %cd_ir_{id}, 1",
                        typed_args.join(", ")
                    );
                    (format!("%cd_fv_{id}"), Some(format!("%cd_ov_{id}")))
                } else {
                    let _ = writeln!(
                        this.body,
                        "  %cd_fv_{id} = call {ret_ty} @{sym}({})",
                        typed_args.join(", ")
                    );
                    (format!("%cd_fv_{id}"), None)
                }
            };

        if needs_epoch_guard && let Some(ref gname) = callee.global_name {
            let (gp, gl) = self.intern_bytes(gname.as_bytes());
            let _ = writeln!(
                self.body,
                "  %ep_{id} = call i64 @pyc_rt_global_fn_epoch()\n\
                 \x20 %ep_ok_{id} = icmp eq i64 %ep_{id}, 0\n\
                 \x20 br i1 %ep_ok_{id}, label %cd_fast_{id}, label %cd_slow_{id}\n\
                 cd_fast_{id}:"
            );
            let (fast_raw, ov_flag) = emit_fast_inner_or_call(self, id, tmp);
            if callee_can_deopt {
                let fast_pred = self.emit_deopt_check(
                    &fast_raw,
                    ov_flag.as_deref(),
                    &format!("%cd_f_ok_{id}"),
                    callee,
                    args,
                    result_ty,
                    fused_box,
                    ctx,
                    tmp,
                );
                let _ = writeln!(self.body, "  br label %cd_done_{id}\ncd_slow_{id}:");
                let mut boxed = Vec::with_capacity(args.len());
                for (i, &a) in args.iter().enumerate() {
                    let pty = callee.param_types.get(i).copied().unwrap_or(IrType::Dyn);
                    let av = ctx.get(a, pty);
                    boxed.push(self.emit_box_for_slow(pty, &av, tmp));
                }
                let (ap, al) = self.emit_pack_u64(&boxed, tmp);
                let _ = writeln!(
                    self.body,
                    "  %cd_gfn_{id} = call i64 @pyc_rt_load_global(ptr {gp}, i64 {gl})\n\
                     \x20 %cd_sr_{id} = call i64 @pyc_rt_call_dyn(i64 %cd_gfn_{id}, ptr {ap}, i32 {al})"
                );
                let slow_val = if fused_box.is_some() {
                    format!("%cd_sr_{id}")
                } else {
                    self.emit_unbox_for_slow(result_ty, &format!("%cd_sr_{id}"), tmp)
                };
                let _ = writeln!(
                    self.body,
                    "  br label %cd_done_{id}\n\
                     cd_done_{id}:\n\
                     \x20 {res_name} = phi {out_llvm_ty} [ %cd_f_ok_{id}, %{fast_pred} ], [ {slow_val}, %cd_slow_{id} ]"
                );
            } else {
                let fast_adapted = if let Some(bty) = fused_box {
                    self.emit_box_for_slow(bty, &fast_raw, tmp)
                } else {
                    fast_raw
                };
                let _ = writeln!(self.body, "  br label %cd_done_{id}\ncd_slow_{id}:");
                let mut boxed = Vec::with_capacity(args.len());
                for (i, &a) in args.iter().enumerate() {
                    let pty = callee.param_types.get(i).copied().unwrap_or(IrType::Dyn);
                    let av = ctx.get(a, pty);
                    boxed.push(self.emit_box_for_slow(pty, &av, tmp));
                }
                let (ap, al) = self.emit_pack_u64(&boxed, tmp);
                let _ = writeln!(
                    self.body,
                    "  %cd_gfn_{id} = call i64 @pyc_rt_load_global(ptr {gp}, i64 {gl})\n\
                     \x20 %cd_sr_{id} = call i64 @pyc_rt_call_dyn(i64 %cd_gfn_{id}, ptr {ap}, i32 {al})"
                );
                let slow_val = if fused_box.is_some() {
                    format!("%cd_sr_{id}")
                } else {
                    self.emit_unbox_for_slow(result_ty, &format!("%cd_sr_{id}"), tmp)
                };
                let _ = writeln!(
                    self.body,
                    "  br label %cd_done_{id}\n\
                     cd_done_{id}:\n\
                     \x20 {res_name} = phi {out_llvm_ty} [ {fast_adapted}, %cd_fast_{id} ], [ {slow_val}, %cd_slow_{id} ]"
                );
            }
        } else {
            let (fast_raw, ov_flag) = emit_fast_inner_or_call(self, id, tmp);
            let _ = self.emit_deopt_check(
                &fast_raw,
                ov_flag.as_deref(),
                res_name,
                callee,
                args,
                result_ty,
                fused_box,
                ctx,
                tmp,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_deopt_check(
        &mut self,
        fast_val: &str,
        ov_flag_i1: Option<&str>,
        out_name: &str,
        callee: &IrFunction,
        args: &[ValueId],
        result_ty: IrType,
        fused_box: Option<IrType>,
        ctx: &InstEmitCtx<'_>,
        tmp: &mut u32,
    ) -> String {
        let id = next_tmp(tmp);
        let out_ir_ty = if fused_box.is_some() {
            IrType::Dyn
        } else {
            result_ty
        };
        let rty = llvm_ty(out_ir_ty);
        let cond_name = if let Some(ov) = ov_flag_i1 {
            ov.to_owned()
        } else {
            let _ = writeln!(
                self.body,
                "  %dt_{id} = call i8 @pyc_rt_take_deopt()\n\
                 \x20 %dc_{id} = icmp ne i8 %dt_{id}, 0"
            );
            format!("%dc_{id}")
        };
        if ctx.need_deopt {
            let _ = writeln!(
                self.body,
                "  br i1 {cond_name}, label %deopt_bb, label %dok_{id}\n\
                 dok_{id}:"
            );
            if let Some(bty) = fused_box {
                let bv = self.emit_box_for_slow(bty, fast_val, tmp);
                let _ = writeln!(self.body, "  {out_name} = add i64 {bv}, 0");
            } else {
                match result_ty {
                    IrType::Float64 => {
                        let _ = writeln!(
                            self.body,
                            "  {out_name} = fadd double {fast_val}, 0x0000000000000000"
                        );
                    }
                    _ => {
                        let _ = writeln!(self.body, "  {out_name} = add {rty} {fast_val}, 0");
                    }
                }
            }
            format!("dok_{id}")
        } else if let Some(fb_id) = callee.deopt_fallback {
            let fb_sym = self.fn_sym(fb_id);
            let _ = writeln!(
                self.body,
                "  br i1 {cond_name}, label %dfb_{id}, label %dok_{id}\n\
                 dfb_{id}:"
            );
            let mut boxed = Vec::with_capacity(args.len());
            for (i, &a) in args.iter().enumerate() {
                let pty = callee.param_types.get(i).copied().unwrap_or(IrType::Dyn);
                let av = ctx.get(a, pty);
                let bv = self.emit_box_for_slow(pty, &av, tmp);
                boxed.push(format!("i64 {bv}"));
            }
            let _ = writeln!(
                self.body,
                "  %dfbr_{id} = call i64 @{fb_sym}({})",
                boxed.join(", ")
            );
            let fb_res = if fused_box.is_some() {
                format!("%dfbr_{id}")
            } else {
                self.emit_unbox_for_slow(result_ty, &format!("%dfbr_{id}"), tmp)
            };
            let _ = writeln!(self.body, "  br label %dm_{id}\ndok_{id}:");
            let fast_adapted = if let Some(bty) = fused_box {
                self.emit_box_for_slow(bty, fast_val, tmp)
            } else {
                fast_val.to_owned()
            };
            let _ = writeln!(
                self.body,
                "  br label %dm_{id}\n\
                 dm_{id}:\n\
                 \x20 {out_name} = phi {rty} [ {fast_adapted}, %dok_{id} ], [ {fb_res}, %dfb_{id} ]"
            );
            format!("dm_{id}")
        } else {
            format!("cd_fast_{id}")
        }
    }

    pub(super) fn emit_box_for_slow(&mut self, ty: IrType, val: &str, tmp: &mut u32) -> String {
        let id = next_tmp(tmp);
        match ty {
            IrType::Dyn => val.to_owned(),
            IrType::Int64 => {
                let _ = writeln!(
                    self.body,
                    "  %sb_{id} = call i64 @pyc_rt_box_int(i64 {val})"
                );
                format!("%sb_{id}")
            }
            IrType::Float64 => {
                let _ = writeln!(
                    self.body,
                    "  %sb_{id} = call i64 @pyc_rt_box_float(double {val})"
                );
                format!("%sb_{id}")
            }
            IrType::Bool => {
                let _ = writeln!(
                    self.body,
                    "  %sb_{id} = call i64 @pyc_rt_box_bool(i8 {val})"
                );
                format!("%sb_{id}")
            }
        }
    }

    pub(super) fn emit_unbox_for_slow(&mut self, ty: IrType, val: &str, tmp: &mut u32) -> String {
        let id = next_tmp(tmp);
        match ty {
            IrType::Dyn => val.to_owned(),
            IrType::Int64 => {
                let _ = writeln!(
                    self.body,
                    "  %su_{id} = call i64 @pyc_rt_unbox_int(i64 {val})"
                );
                format!("%su_{id}")
            }
            IrType::Float64 => {
                let _ = writeln!(
                    self.body,
                    "  %su_{id} = call double @pyc_rt_unbox_float(i64 {val})"
                );
                format!("%su_{id}")
            }
            IrType::Bool => {
                let _ = writeln!(
                    self.body,
                    "  %su_{id} = call i8 @pyc_rt_unbox_bool(i64 {val})"
                );
                format!("%su_{id}")
            }
        }
    }

    pub(super) fn emit_pack_u64(&mut self, vals: &[String], tmp: &mut u32) -> (String, usize) {
        if vals.is_empty() {
            return ("null".to_owned(), 0);
        }
        for (i, v) in vals.iter().enumerate() {
            let id = next_tmp(tmp);
            let _ = writeln!(
                self.body,
                "  %pk_{id} = getelementptr inbounds i64, ptr %pack_buf, i64 {i}\n\
                 \x20 store i64 {v}, ptr %pk_{id}, align 8"
            );
        }
        ("%pack_buf".to_owned(), vals.len())
    }

    pub(super) fn emit_make_list_tmp(&mut self, vals: &[String], tmp: &mut u32) -> String {
        let (ptr, len) = self.emit_pack_u64(vals, tmp);
        let id = next_tmp(tmp);
        let _ = writeln!(
            self.body,
            "  %ml_{id} = call i64 @pyc_rt_make_list(ptr {ptr}, i32 {len})"
        );
        format!("%ml_{id}")
    }
}
