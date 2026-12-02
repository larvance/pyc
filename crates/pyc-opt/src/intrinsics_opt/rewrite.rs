//! Guarded fast-path + fallback CFG synthesis for single intrinsic call sites.

use pyc_ir::{
    BlockId, CmpKind, IrFunction, IrInst, IrOp, IrType, LocalId, MathBinaryOp, MathUnaryOp,
    Terminator, ValueId,
};

use super::guarded::{IntrinsicKind, IntrinsicSite};

/// Emits a `Dyn -> Float64` conversion guard (`IsFloat -> UnboxFloat`, `IsInt -> IntToFloat(UnboxInt)`,
/// else jump to `fallback_bb`), storing the result into a freshly allocated `Float64` local slot
/// and returning `(ok_bb, f64_local)`.
fn emit_dyn_to_f64_guard(
    func: &mut IrFunction,
    entry_bb: BlockId,
    arg: ValueId,
    fallback_bb: BlockId,
) -> (BlockId, LocalId) {
    let slot_id = func.locals.len();
    let f_loc = func.new_local(
        format!("__intr_f64_{slot_id}"),
        IrType::Float64,
        None,
        false,
        false,
    );
    let is_f = func.emit(entry_bb, IrType::Bool, IrOp::IsFloat(arg));
    let f_bb = func.new_block();
    let chk_i_bb = func.new_block();
    let i_bb = func.new_block();
    let ok_bb = func.new_block();

    func.terminate(entry_bb, Terminator::branch(is_f, f_bb, chk_i_bb));

    let uf = func.emit(f_bb, IrType::Float64, IrOp::UnboxFloat(arg));
    func.emit(f_bb, IrType::Dyn, IrOp::StoreLocal(f_loc, uf));
    func.terminate(f_bb, Terminator::jump(ok_bb));

    let is_i = func.emit(chk_i_bb, IrType::Bool, IrOp::IsInt(arg));
    func.terminate(chk_i_bb, Terminator::branch(is_i, i_bb, fallback_bb));

    let ui = func.emit(i_bb, IrType::Int64, IrOp::UnboxInt(arg));
    let fi = func.emit(i_bb, IrType::Float64, IrOp::IntToFloat(ui));
    func.emit(i_bb, IrType::Dyn, IrOp::StoreLocal(f_loc, fi));
    func.terminate(i_bb, Terminator::jump(ok_bb));

    (ok_bb, f_loc)
}

/// Emits `(x - x) == 0.0` finiteness check (`true` iff `x` is neither `NaN` nor `+/-Inf`).
fn emit_is_finite_f64(func: &mut IrFunction, bb: BlockId, x: ValueId) -> ValueId {
    let diff = func.emit(bb, IrType::Float64, IrOp::FloatSub(x, x));
    let zero = func.emit(bb, IrType::Float64, IrOp::ConstFloat(0.0));
    func.emit(bb, IrType::Bool, IrOp::FloatCmp(CmpKind::Eq, diff, zero))
}

pub(super) fn rewrite_single_intrinsic(
    func: &mut IrFunction,
    site: &IntrinsicSite,
    load_ep: Option<LocalId>,
    store_ep: Option<LocalId>,
    epoch_provably_zero: bool,
) {
    let call_bb = BlockId(site.bb_idx as u32);
    let orig_res = func.blocks[site.bb_idx].insts[site.inst_idx].result;

    // Truncate `call_bb` right before the `CallDyn` instruction (removing `CallDyn` + `CheckExc`).
    func.blocks[site.bb_idx].insts.truncate(site.inst_idx);

    // Direct zero-overhead lowering for `print(...)` when `epoch_provably_zero` is proven!
    if matches!(site.kind, IntrinsicKind::Print) && epoch_provably_zero {
        func.blocks[site.bb_idx].insts.push(IrInst {
            result: orig_res,
            ty: IrType::Dyn,
            op: IrOp::FastPrint(site.args.clone()),
        });
        let exc = func.emit(call_bb, IrType::Bool, IrOp::CheckExc);
        func.terminate(call_bb, Terminator::branch(exc, site.exc_bb, site.cont_bb));
        return;
    }

    // Since every non-Print guarded intrinsic's fast path is non-raising and `fallback_bb`
    // re-emits `SetLine(ln)`, sink a redundant trailing `SetLine(ln)` off the hot path when no
    // raising op remains after it in `call_bb`.
    if !matches!(site.kind, IntrinsicKind::Print)
        && let Some(ln) = site.line
    {
        let insts = &mut func.blocks[site.bb_idx].insts;
        let mut sink_pos: Option<usize> = None;
        for i in (0..insts.len()).rev() {
            match insts[i].op {
                IrOp::SetLine(l) if l == ln => {
                    sink_pos = Some(i);
                    break;
                }
                IrOp::ConstNone
                | IrOp::ConstInt(_)
                | IrOp::ConstFloat(_)
                | IrOp::ConstBool(_)
                | IrOp::BoxInt(_)
                | IrOp::BoxFloat(_)
                | IrOp::BoxBool(_)
                | IrOp::UnboxInt(_)
                | IrOp::UnboxFloat(_)
                | IrOp::IntToFloat(_)
                | IrOp::LoadLocal(_)
                | IrOp::Copy(_) => continue,
                _ => break,
            }
        }
        if let Some(pos) = sink_pos {
            insts[pos].op = IrOp::ConstNone;
        }
    }

    let res_tag = func.locals.len();
    let res_loc = func.new_local(
        format!("__intr_res_{res_tag}"),
        IrType::Dyn,
        None,
        false,
        false,
    );

    let fast_entry_bb = func.new_block();
    let fallback_bb = func.new_block();
    let join_bb = func.new_block();

    // Entry guard: skip `CheckGlobalEpoch` completely when `epoch_provably_zero` is true.
    if epoch_provably_zero {
        func.terminate(call_bb, Terminator::jump(fast_entry_bb));
    } else {
        let ep_ok = if let Some(eloc) = load_ep {
            func.emit(call_bb, IrType::Bool, IrOp::LoadLocal(eloc))
        } else {
            let ep = func.emit(call_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
            if let Some(eloc) = store_ep {
                func.emit(call_bb, IrType::Dyn, IrOp::StoreLocal(eloc, ep));
            }
            ep
        };
        func.terminate(
            call_bb,
            Terminator::branch(ep_ok, fast_entry_bb, fallback_bb),
        );
    }

    // Populate `join_bb` with the original `ValueId` result, then jump to `site.cont_bb`.
    func.blocks[join_bb.index()].insts.push(IrInst {
        result: orig_res,
        ty: IrType::Dyn,
        op: IrOp::LoadLocal(res_loc),
    });
    func.terminate(join_bb, Terminator::jump(site.cont_bb));

    // Populate cold `fallback_bb` reconstructing exact dynamic lookup + CallDyn + CheckExc.
    emit_intrinsic_fallback(func, fallback_bb, site, res_loc, join_bb, store_ep);

    // Emit the type-guarded fast path for this intrinsic.
    match &site.kind {
        IntrinsicKind::MathUnary(op) => {
            let (ok_bb, x_loc) =
                emit_dyn_to_f64_guard(func, fast_entry_bb, site.args[0], fallback_bb);
            let x = func.emit(ok_bb, IrType::Float64, IrOp::LoadLocal(x_loc));
            match op {
                MathUnaryOp::Fabs => {
                    let v = func.emit(ok_bb, IrType::Float64, IrOp::FloatUnaryMath(*op, x));
                    let bv = func.emit(ok_bb, IrType::Dyn, IrOp::BoxFloat(v));
                    func.emit(ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                    func.terminate(ok_bb, Terminator::jump(join_bb));
                }
                MathUnaryOp::Sin | MathUnaryOp::Cos | MathUnaryOp::Tan => {
                    let fin = emit_is_finite_f64(func, ok_bb, x);
                    let run_bb = func.new_block();
                    func.terminate(ok_bb, Terminator::branch(fin, run_bb, fallback_bb));
                    let v = func.emit(run_bb, IrType::Float64, IrOp::FloatUnaryMath(*op, x));
                    let bv = func.emit(run_bb, IrType::Dyn, IrOp::BoxFloat(v));
                    func.emit(run_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                    func.terminate(run_bb, Terminator::jump(join_bb));
                }
                MathUnaryOp::Exp => {
                    let fin = emit_is_finite_f64(func, ok_bb, x);
                    let chk_hi = func.new_block();
                    let run_bb = func.new_block();
                    func.terminate(ok_bb, Terminator::branch(fin, chk_hi, fallback_bb));
                    let hi = func.emit(chk_hi, IrType::Float64, IrOp::ConstFloat(709.78));
                    let in_rng =
                        func.emit(chk_hi, IrType::Bool, IrOp::FloatCmp(CmpKind::LtE, x, hi));
                    func.terminate(chk_hi, Terminator::branch(in_rng, run_bb, fallback_bb));
                    let v = func.emit(run_bb, IrType::Float64, IrOp::FloatUnaryMath(*op, x));
                    let bv = func.emit(run_bb, IrType::Dyn, IrOp::BoxFloat(v));
                    func.emit(run_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                    func.terminate(run_bb, Terminator::jump(join_bb));
                }
                MathUnaryOp::Log => {
                    let fin = emit_is_finite_f64(func, ok_bb, x);
                    let chk_pos = func.new_block();
                    let run_bb = func.new_block();
                    func.terminate(ok_bb, Terminator::branch(fin, chk_pos, fallback_bb));
                    let zero = func.emit(chk_pos, IrType::Float64, IrOp::ConstFloat(0.0));
                    let is_pos =
                        func.emit(chk_pos, IrType::Bool, IrOp::FloatCmp(CmpKind::Gt, x, zero));
                    func.terminate(chk_pos, Terminator::branch(is_pos, run_bb, fallback_bb));
                    let v = func.emit(run_bb, IrType::Float64, IrOp::FloatUnaryMath(*op, x));
                    let bv = func.emit(run_bb, IrType::Dyn, IrOp::BoxFloat(v));
                    func.emit(run_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                    func.terminate(run_bb, Terminator::jump(join_bb));
                }
                MathUnaryOp::Floor | MathUnaryOp::Ceil => {
                    // `fabs(x) < 2^47 - 1` guarantees finite AND exact fit in signed 48-bit int.
                    let ax = func.emit(
                        ok_bb,
                        IrType::Float64,
                        IrOp::FloatUnaryMath(MathUnaryOp::Fabs, x),
                    );
                    let lim = func.emit(
                        ok_bb,
                        IrType::Float64,
                        IrOp::ConstFloat(140_737_488_355_327.0),
                    );
                    let in_rng =
                        func.emit(ok_bb, IrType::Bool, IrOp::FloatCmp(CmpKind::Lt, ax, lim));
                    let run_bb = func.new_block();
                    func.terminate(ok_bb, Terminator::branch(in_rng, run_bb, fallback_bb));
                    let fv = func.emit(run_bb, IrType::Float64, IrOp::FloatUnaryMath(*op, x));
                    let iv = func.emit(run_bb, IrType::Int64, IrOp::FloatToInt(fv));
                    let bv = func.emit(run_bb, IrType::Dyn, IrOp::BoxInt(iv));
                    func.emit(run_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                    func.terminate(run_bb, Terminator::jump(join_bb));
                }
            }
        }
        IntrinsicKind::MathBinary(op) => {
            let (ok1, x_loc) =
                emit_dyn_to_f64_guard(func, fast_entry_bb, site.args[0], fallback_bb);
            let (ok2, y_loc) = emit_dyn_to_f64_guard(func, ok1, site.args[1], fallback_bb);
            let x = func.emit(ok2, IrType::Float64, IrOp::LoadLocal(x_loc));
            let y = func.emit(ok2, IrType::Float64, IrOp::LoadLocal(y_loc));
            let fx = emit_is_finite_f64(func, ok2, x);
            let chk_y = func.new_block();
            func.terminate(ok2, Terminator::branch(fx, chk_y, fallback_bb));
            let fy = emit_is_finite_f64(func, chk_y, y);
            let run_bb = func.new_block();
            if *op == MathBinaryOp::Pow {
                // Fast path for `x > 0.0` (avoids negative base domain errors and 0**neg errors).
                let chk_x_pos = func.new_block();
                func.terminate(chk_y, Terminator::branch(fy, chk_x_pos, fallback_bb));
                let zero = func.emit(chk_x_pos, IrType::Float64, IrOp::ConstFloat(0.0));
                let xpos = func.emit(
                    chk_x_pos,
                    IrType::Bool,
                    IrOp::FloatCmp(CmpKind::Gt, x, zero),
                );
                func.terminate(chk_x_pos, Terminator::branch(xpos, run_bb, fallback_bb));
            } else {
                func.terminate(chk_y, Terminator::branch(fy, run_bb, fallback_bb));
            }
            let r = func.emit(run_bb, IrType::Float64, IrOp::FloatBinaryMath(*op, x, y));
            let fr = emit_is_finite_f64(func, run_bb, r);
            let store_bb = func.new_block();
            func.terminate(run_bb, Terminator::branch(fr, store_bb, fallback_bb));
            let br = func.emit(store_bb, IrType::Dyn, IrOp::BoxFloat(r));
            func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, br));
            func.terminate(store_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::MathFma => {
            let (ok1, x_loc) =
                emit_dyn_to_f64_guard(func, fast_entry_bb, site.args[0], fallback_bb);
            let (ok2, y_loc) = emit_dyn_to_f64_guard(func, ok1, site.args[1], fallback_bb);
            let (ok3, z_loc) = emit_dyn_to_f64_guard(func, ok2, site.args[2], fallback_bb);
            let x = func.emit(ok3, IrType::Float64, IrOp::LoadLocal(x_loc));
            let y = func.emit(ok3, IrType::Float64, IrOp::LoadLocal(y_loc));
            let z = func.emit(ok3, IrType::Float64, IrOp::LoadLocal(z_loc));
            let fx = emit_is_finite_f64(func, ok3, x);
            let chk_y = func.new_block();
            let chk_z = func.new_block();
            let run_bb = func.new_block();
            let store_bb = func.new_block();
            func.terminate(ok3, Terminator::branch(fx, chk_y, fallback_bb));
            let fy = emit_is_finite_f64(func, chk_y, y);
            func.terminate(chk_y, Terminator::branch(fy, chk_z, fallback_bb));
            let fz = emit_is_finite_f64(func, chk_z, z);
            func.terminate(chk_z, Terminator::branch(fz, run_bb, fallback_bb));
            let r = func.emit(run_bb, IrType::Float64, IrOp::FloatFma(x, y, z));
            let fr = emit_is_finite_f64(func, run_bb, r);
            func.terminate(run_bb, Terminator::branch(fr, store_bb, fallback_bb));
            let br = func.emit(store_bb, IrType::Dyn, IrOp::BoxFloat(r));
            func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, br));
            func.terminate(store_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::Abs => {
            let a = site.args[0];
            let is_i = func.emit(fast_entry_bb, IrType::Bool, IrOp::IsInt(a));
            let i_bb = func.new_block();
            let chk_f_bb = func.new_block();
            let f_bb = func.new_block();
            func.terminate(fast_entry_bb, Terminator::branch(is_i, i_bb, chk_f_bb));

            // Inline 48-bit int: `-i` can never overflow signed 64-bit `i64`!
            let raw = func.emit(i_bb, IrType::Int64, IrOp::UnboxInt(a));
            let zero = func.emit(i_bb, IrType::Int64, IrOp::ConstInt(0));
            let is_neg = func.emit(i_bb, IrType::Bool, IrOp::IntCmp(CmpKind::Lt, raw, zero));
            let neg_bb = func.new_block();
            let pos_bb = func.new_block();
            func.terminate(i_bb, Terminator::branch(is_neg, neg_bb, pos_bb));

            let nr = func.emit(neg_bb, IrType::Int64, IrOp::IntNeg(raw));
            let bnr = func.emit(neg_bb, IrType::Dyn, IrOp::BoxInt(nr));
            func.emit(neg_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bnr));
            func.terminate(neg_bb, Terminator::jump(join_bb));

            func.emit(pos_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, a));
            func.terminate(pos_bb, Terminator::jump(join_bb));

            let is_f = func.emit(chk_f_bb, IrType::Bool, IrOp::IsFloat(a));
            func.terminate(chk_f_bb, Terminator::branch(is_f, f_bb, fallback_bb));

            let rf = func.emit(f_bb, IrType::Float64, IrOp::UnboxFloat(a));
            let af = func.emit(
                f_bb,
                IrType::Float64,
                IrOp::FloatUnaryMath(MathUnaryOp::Fabs, rf),
            );
            let baf = func.emit(f_bb, IrType::Dyn, IrOp::BoxFloat(af));
            func.emit(f_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, baf));
            func.terminate(f_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::Min | IntrinsicKind::Max => {
            let is_min = matches!(site.kind, IntrinsicKind::Min);
            let cmp = if is_min { CmpKind::Lt } else { CmpKind::Gt };
            if site.args.len() == 2 {
                let (a, b) = (site.args[0], site.args[1]);
                let ia = func.emit(fast_entry_bb, IrType::Bool, IrOp::IsInt(a));
                let chk_ib = func.new_block();
                let int_bb = func.new_block();
                let chk_fa = func.new_block();
                let chk_fb = func.new_block();
                let flt_bb = func.new_block();
                let pick_a = func.new_block();
                let pick_b = func.new_block();

                func.terminate(fast_entry_bb, Terminator::branch(ia, chk_ib, chk_fa));
                let ib = func.emit(chk_ib, IrType::Bool, IrOp::IsInt(b));
                func.terminate(chk_ib, Terminator::branch(ib, int_bb, fallback_bb));

                let ua = func.emit(int_bb, IrType::Int64, IrOp::UnboxInt(a));
                let ub = func.emit(int_bb, IrType::Int64, IrOp::UnboxInt(b));
                let take_b_i = func.emit(int_bb, IrType::Bool, IrOp::IntCmp(cmp, ub, ua));
                func.terminate(int_bb, Terminator::branch(take_b_i, pick_b, pick_a));

                let fa = func.emit(chk_fa, IrType::Bool, IrOp::IsFloat(a));
                func.terminate(chk_fa, Terminator::branch(fa, chk_fb, fallback_bb));
                let fb = func.emit(chk_fb, IrType::Bool, IrOp::IsFloat(b));
                func.terminate(chk_fb, Terminator::branch(fb, flt_bb, fallback_bb));

                let ufa = func.emit(flt_bb, IrType::Float64, IrOp::UnboxFloat(a));
                let ufb = func.emit(flt_bb, IrType::Float64, IrOp::UnboxFloat(b));
                let take_b_f = func.emit(flt_bb, IrType::Bool, IrOp::FloatCmp(cmp, ufb, ufa));
                func.terminate(flt_bb, Terminator::branch(take_b_f, pick_b, pick_a));

                func.emit(pick_a, IrType::Dyn, IrOp::StoreLocal(res_loc, a));
                func.terminate(pick_a, Terminator::jump(join_bb));

                func.emit(pick_b, IrType::Dyn, IrOp::StoreLocal(res_loc, b));
                func.terminate(pick_b, Terminator::jump(join_bb));
            } else {
                // N-arg (3..=8) all-int or all-float fast path with exact CPython tie/NaN order.
                let chk_flt_entry = func.new_block();
                let mut cur_i_chk = fast_entry_bb;
                let ia0 = func.emit(cur_i_chk, IrType::Bool, IrOp::IsInt(site.args[0]));
                let next_i_chk = func.new_block();
                func.terminate(
                    cur_i_chk,
                    Terminator::branch(ia0, next_i_chk, chk_flt_entry),
                );
                cur_i_chk = next_i_chk;
                for &arg in &site.args[1..] {
                    let ok = func.emit(cur_i_chk, IrType::Bool, IrOp::IsInt(arg));
                    let nxt = func.new_block();
                    func.terminate(cur_i_chk, Terminator::branch(ok, nxt, fallback_bb));
                    cur_i_chk = nxt;
                }
                let best_i_loc = func.new_local(
                    format!("__intr_best_i_{}", func.locals.len()),
                    IrType::Int64,
                    None,
                    false,
                    false,
                );
                let init_i = func.emit(cur_i_chk, IrType::Int64, IrOp::UnboxInt(site.args[0]));
                func.emit(cur_i_chk, IrType::Dyn, IrOp::StoreLocal(best_i_loc, init_i));
                let mut cur_i = cur_i_chk;
                for &arg in &site.args[1..] {
                    let cand = func.emit(cur_i, IrType::Int64, IrOp::UnboxInt(arg));
                    let cur_best = func.emit(cur_i, IrType::Int64, IrOp::LoadLocal(best_i_loc));
                    let better = func.emit(cur_i, IrType::Bool, IrOp::IntCmp(cmp, cand, cur_best));
                    let upd_bb = func.new_block();
                    let next_bb = func.new_block();
                    func.terminate(cur_i, Terminator::branch(better, upd_bb, next_bb));
                    func.emit(upd_bb, IrType::Dyn, IrOp::StoreLocal(best_i_loc, cand));
                    func.terminate(upd_bb, Terminator::jump(next_bb));
                    cur_i = next_bb;
                }
                let final_i = func.emit(cur_i, IrType::Int64, IrOp::LoadLocal(best_i_loc));
                let boxed_i = func.emit(cur_i, IrType::Dyn, IrOp::BoxInt(final_i));
                func.emit(cur_i, IrType::Dyn, IrOp::StoreLocal(res_loc, boxed_i));
                func.terminate(cur_i, Terminator::jump(join_bb));

                // All-float chain.
                let mut cur_f_chk = chk_flt_entry;
                for &arg in &site.args {
                    let ok = func.emit(cur_f_chk, IrType::Bool, IrOp::IsFloat(arg));
                    let nxt = func.new_block();
                    func.terminate(cur_f_chk, Terminator::branch(ok, nxt, fallback_bb));
                    cur_f_chk = nxt;
                }
                let best_f_loc = func.new_local(
                    format!("__intr_best_f_{}", func.locals.len()),
                    IrType::Float64,
                    None,
                    false,
                    false,
                );
                let init_f = func.emit(cur_f_chk, IrType::Float64, IrOp::UnboxFloat(site.args[0]));
                func.emit(cur_f_chk, IrType::Dyn, IrOp::StoreLocal(best_f_loc, init_f));
                let mut cur_f = cur_f_chk;
                for &arg in &site.args[1..] {
                    let cand = func.emit(cur_f, IrType::Float64, IrOp::UnboxFloat(arg));
                    let cur_best = func.emit(cur_f, IrType::Float64, IrOp::LoadLocal(best_f_loc));
                    let better =
                        func.emit(cur_f, IrType::Bool, IrOp::FloatCmp(cmp, cand, cur_best));
                    let upd_bb = func.new_block();
                    let next_bb = func.new_block();
                    func.terminate(cur_f, Terminator::branch(better, upd_bb, next_bb));
                    func.emit(upd_bb, IrType::Dyn, IrOp::StoreLocal(best_f_loc, cand));
                    func.terminate(upd_bb, Terminator::jump(next_bb));
                    cur_f = next_bb;
                }
                let final_f = func.emit(cur_f, IrType::Float64, IrOp::LoadLocal(best_f_loc));
                let boxed_f = func.emit(cur_f, IrType::Dyn, IrOp::BoxFloat(final_f));
                func.emit(cur_f, IrType::Dyn, IrOp::StoreLocal(res_loc, boxed_f));
                func.terminate(cur_f, Terminator::jump(join_bb));
            }
        }
        IntrinsicKind::Len => {
            let n = func.emit(fast_entry_bb, IrType::Int64, IrOp::FastLen(site.args[0]));
            let z = func.emit(fast_entry_bb, IrType::Int64, IrOp::ConstInt(0));
            let ok = func.emit(
                fast_entry_bb,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::GtE, n, z),
            );
            let store_bb = func.new_block();
            func.terminate(fast_entry_bb, Terminator::branch(ok, store_bb, fallback_bb));
            let bn = func.emit(store_bb, IrType::Dyn, IrOp::BoxInt(n));
            func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bn));
            func.terminate(store_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::Ord => {
            let cp = func.emit(fast_entry_bb, IrType::Int64, IrOp::FastOrd(site.args[0]));
            let z = func.emit(fast_entry_bb, IrType::Int64, IrOp::ConstInt(0));
            let ok = func.emit(
                fast_entry_bb,
                IrType::Bool,
                IrOp::IntCmp(CmpKind::GtE, cp, z),
            );
            let store_bb = func.new_block();
            func.terminate(fast_entry_bb, Terminator::branch(ok, store_bb, fallback_bb));
            let bcp = func.emit(store_bb, IrType::Dyn, IrOp::BoxInt(cp));
            func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bcp));
            func.terminate(store_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::Chr => {
            let a = site.args[0];
            let is_i = func.emit(fast_entry_bb, IrType::Bool, IrOp::IsInt(a));
            let run_bb = func.new_block();
            let store_bb = func.new_block();
            func.terminate(fast_entry_bb, Terminator::branch(is_i, run_bb, fallback_bb));
            let raw = func.emit(run_bb, IrType::Int64, IrOp::UnboxInt(a));
            let s = func.emit(run_bb, IrType::Dyn, IrOp::FastChr(raw));
            let bad = func.emit(run_bb, IrType::Bool, IrOp::IsStopIter(s));
            func.terminate(run_bb, Terminator::branch(bad, fallback_bb, store_bb));
            func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, s));
            func.terminate(store_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::Print => {
            let v = func.emit(
                fast_entry_bb,
                IrType::Dyn,
                IrOp::FastPrint(site.args.clone()),
            );
            let exc = func.emit(fast_entry_bb, IrType::Bool, IrOp::CheckExc);
            let ok_bb = func.new_block();
            func.terminate(fast_entry_bb, Terminator::branch(exc, site.exc_bb, ok_bb));
            func.emit(ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, v));
            func.terminate(ok_bb, Terminator::jump(join_bb));
        }
        IntrinsicKind::IsInstance { tag, .. } => {
            let x = site.args[0];
            if *tag == 2 {
                // `bool` cannot be subclassed in Python: inline 2-instruction check!
                let b = func.emit(fast_entry_bb, IrType::Bool, IrOp::IsBool(x));
                let bb_val = func.emit(fast_entry_bb, IrType::Dyn, IrOp::BoxBool(b));
                func.emit(
                    fast_entry_bb,
                    IrType::Dyn,
                    IrOp::StoreLocal(res_loc, bb_val),
                );
                func.terminate(fast_entry_bb, Terminator::jump(join_bb));
            } else {
                let rc = func.emit(
                    fast_entry_bb,
                    IrType::Int64,
                    IrOp::IsInstanceBuiltin(x, *tag),
                );
                let z = func.emit(fast_entry_bb, IrType::Int64, IrOp::ConstInt(0));
                let known = func.emit(
                    fast_entry_bb,
                    IrType::Bool,
                    IrOp::IntCmp(CmpKind::GtE, rc, z),
                );
                let store_bb = func.new_block();
                func.terminate(
                    fast_entry_bb,
                    Terminator::branch(known, store_bb, fallback_bb),
                );
                let b = func.emit(store_bb, IrType::Bool, IrOp::IntCmp(CmpKind::NotEq, rc, z));
                let bv = func.emit(store_bb, IrType::Dyn, IrOp::BoxBool(b));
                func.emit(store_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, bv));
                func.terminate(store_bb, Terminator::jump(join_bb));
            }
        }
    }
}

fn emit_intrinsic_fallback(
    func: &mut IrFunction,
    fallback_bb: BlockId,
    site: &IntrinsicSite,
    res_loc: LocalId,
    join_bb: BlockId,
    refresh_ep: Option<LocalId>,
) {
    if let Some(ln) = site.line {
        func.emit(fallback_bb, IrType::Dyn, IrOp::SetLine(ln));
    }
    let g = func.emit(
        fallback_bb,
        IrType::Dyn,
        IrOp::LoadGlobal(site.fallback_global.clone()),
    );
    let exc_g = func.emit(fallback_bb, IrType::Bool, IrOp::CheckExc);
    let after_g_bb = func.new_block();
    func.terminate(
        fallback_bb,
        Terminator::branch(exc_g, site.exc_bb, after_g_bb),
    );

    let (callee_bb, callee_val) = if let Some(ref attr) = site.fallback_attr {
        let f_val = func.emit(after_g_bb, IrType::Dyn, IrOp::GetAttr(g, attr.clone()));
        let exc_a = func.emit(after_g_bb, IrType::Bool, IrOp::CheckExc);
        let next_bb = func.new_block();
        func.terminate(after_g_bb, Terminator::branch(exc_a, site.exc_bb, next_bb));
        (next_bb, f_val)
    } else {
        (after_g_bb, g)
    };

    let (call_bb, call_args) = if let IntrinsicKind::IsInstance { ref type_name, .. } = site.kind {
        let tv = func.emit(callee_bb, IrType::Dyn, IrOp::LoadGlobal(type_name.clone()));
        let exc_t = func.emit(callee_bb, IrType::Bool, IrOp::CheckExc);
        let next_bb = func.new_block();
        func.terminate(callee_bb, Terminator::branch(exc_t, site.exc_bb, next_bb));
        (next_bb, vec![site.args[0], tv])
    } else {
        (callee_bb, site.args.clone())
    };

    let call_res = func.emit(
        call_bb,
        IrType::Dyn,
        IrOp::CallDyn {
            callee: callee_val,
            args: call_args,
            kw_names: Vec::new(),
            kw_vals: Vec::new(),
        },
    );
    let exc_c = func.emit(call_bb, IrType::Bool, IrOp::CheckExc);
    let ok_bb = func.new_block();
    func.terminate(call_bb, Terminator::branch(exc_c, site.exc_bb, ok_bb));
    func.emit(ok_bb, IrType::Dyn, IrOp::StoreLocal(res_loc, call_res));
    if let Some(eloc) = refresh_ep {
        let refreshed = func.emit(ok_bb, IrType::Bool, IrOp::CheckGlobalEpoch);
        func.emit(ok_bb, IrType::Dyn, IrOp::StoreLocal(eloc, refreshed));
    }
    func.terminate(ok_bb, Terminator::jump(join_bb));
}

// =========================================================================
// 2. `list.append` Fast Path & Zero-`BoundMethod` `CallMethod` Fusion
// =========================================================================
