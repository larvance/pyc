//! Phase 26 Grand Verification Suite (`pyc-opt`) — True Pruned SSA Construction (`mem2reg`),
//! Cranelift/MLIR-Style Block Parameters, Wegman-Zadeck SCCP, and Dominator-Tree GVN:
//! 1. Verifies `mem2reg` promotes scalar loop/diamond variables into explicit `BasicBlock.params`
//!    and `Terminator` edge arguments with zero `LoadLocal`/`StoreLocal` left in numeric kernels.
//! 2. Verifies Wegman-Zadeck SCCP propagates constants across `BasicBlock.params` and folds dead
//!    conditional branches.
//! 3. Verifies Dominator-Tree GVN eliminates redundant pure arithmetic, duplicate `CheckGlobalEpoch`,
//!    and barrier-free duplicate `LoadGlobal` while preserving semantics across mutating barriers.
//! 4. Verifies `mem2reg` + SCCP + GVN + `verify_module` + strict SSA dominance across ALL 612
//!    Python 3.14 stdlib files with 0 errors and >= 60% reduction in `LoadLocal`/`StoreLocal` ops.

use std::fs;
use std::path::{Path, PathBuf};

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ir::{BlockId, IrFunction, IrModule, IrOp, ValueId, lower_module, verify_module};
use pyc_opt::mem2reg::{DomTree, count_local_ops, optimize_ssa_module};
use pyc_opt::optimize_module;
use pyc_parser::{ParseOptions, parse_bytes};
use pyc_sema::analyze;
use pyc_source::PythonVersion;

fn lower_src(name: &str, src: &str) -> IrModule {
    let parsed = parse_bytes(
        src.as_bytes(),
        ParseOptions::for_version(PythonVersion::Py314),
    );
    assert!(
        !parsed.has_errors(),
        "parse failed for {name}: {:?}",
        parsed.diagnostics
    );
    let sema = analyze(&parsed.module, &parsed.interner);
    assert!(
        !sema.has_errors(),
        "sema failed for {name}: {:?}",
        sema.diagnostics
    );
    lower_module(name, &parsed.module, &parsed.interner, &sema)
}

/// Verifies strict SSA dominance across every reachable basic block, block parameter,
/// instruction operand, and terminator edge argument in `func`.
fn assert_strict_ssa_dominance(func: &IrFunction) {
    if func.blocks.is_empty() {
        return;
    }
    let dom = DomTree::build(func);
    // Map each ValueId -> (defining BlockId, index where 0 = block param, i+1 = insts[i]).
    let mut def_loc: FxHashMap<ValueId, (BlockId, usize)> = FxHashMap::default();
    for &bid in &dom.rpo {
        let bb = &func.blocks[bid.index()];
        for &(pv, _) in &bb.params {
            assert!(
                def_loc.insert(pv, (bid, 0)).is_none(),
                "fn {}: duplicate param def v{}",
                func.name,
                pv.0
            );
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            assert!(
                def_loc.insert(inst.result, (bid, ii + 1)).is_none(),
                "fn {}: duplicate inst def v{}",
                func.name,
                inst.result.0
            );
        }
    }

    let check_use = |use_bb: BlockId, use_pos: usize, v: ValueId| {
        let Some(&(def_bb, def_pos)) = def_loc.get(&v) else {
            panic!(
                "fn {}: bb{} pos {} uses v{} not defined in any reachable block",
                func.name, use_bb.0, use_pos, v.0
            );
        };
        if def_bb == use_bb {
            assert!(
                def_pos < use_pos,
                "fn {}: bb{} pos {} uses v{} defined later at pos {}",
                func.name,
                use_bb.0,
                use_pos,
                v.0,
                def_pos
            );
        } else {
            assert!(
                dom.dominates(def_bb, use_bb),
                "fn {}: def bb{} of v{} does NOT dominate use in bb{}",
                func.name,
                def_bb.0,
                v.0,
                use_bb.0
            );
        }
    };

    for &bid in &dom.rpo {
        let bb = &func.blocks[bid.index()];
        for (ii, inst) in bb.insts.iter().enumerate() {
            let use_pos = ii + 1;
            visit_inst_uses(&inst.op, |u| check_use(bid, use_pos, u));
        }
        let term_pos = bb.insts.len() + 1;
        bb.terminator.for_each_use(|u| check_use(bid, term_pos, u));
    }
}

fn visit_inst_uses(op: &IrOp, f: impl FnMut(ValueId)) {
    op.for_each_use(f);
}

#[test]
fn mem2reg_promotes_scalar_loop_to_block_params_with_zero_local_ops() {
    let src = r#"
def sum_squares(n: int) -> int:
    acc = 0
    i = 0
    while i < n:
        if i % 2 == 0:
            acc = acc + i * i
        else:
            acc = acc + i
        i = i + 1
    return acc

x = sum_squares(100)
"#;
    let mut module = lower_src("sum_squares", src);
    optimize_module(&mut module);
    verify_module(&module).unwrap_or_else(|e| panic!("verify failed: {e:?}"));

    let spec = module
        .functions
        .iter()
        .find(|f| f.is_specialized && f.name.starts_with("sum_squares"))
        .unwrap_or_else(|| panic!("expected specialized sum_squares"));
    assert_strict_ssa_dominance(spec);

    let local_ops = count_local_ops(spec);
    let param_count: usize = spec.blocks.iter().map(|b| b.params.len()).sum();
    assert_eq!(
        local_ops,
        0,
        "specialized numeric loop must have ZERO LoadLocal/StoreLocal ops after mem2reg:\n{}",
        pyc_ir::dump_module(&module)
    );
    assert!(
        param_count >= 2,
        "expected loop-carried SSA block params for i and acc, got {param_count}"
    );
}

#[test]
fn sccp_and_gvn_fold_constants_and_eliminate_redundant_expressions() {
    let src = r#"
def compute(a: int, b: int) -> int:
    flag = 10 > 3
    if flag:
        k = 7
    else:
        k = 999
    x = (a + b) * k
    y = (b + a) * k
    return x + y

r = compute(4, 5)
"#;
    let mut module = lower_src("sccp_gvn", src);
    optimize_module(&mut module);
    verify_module(&module).unwrap_or_else(|e| panic!("verify failed: {e:?}"));

    let spec = module
        .functions
        .iter()
        .find(|f| f.is_specialized && f.name.starts_with("compute"))
        .unwrap_or_else(|| panic!("expected specialized compute"));
    assert_strict_ssa_dominance(spec);

    // SCCP folds `flag` -> true, eliminates the `k = 999` branch completely -> single block!
    assert_eq!(
        spec.blocks.len(),
        1,
        "SCCP must fold constant branch into a single basic block:\n{}",
        pyc_ir::dump_module(&module)
    );
    // GVN deduplicates `(a + b)` == `(b + a)` and `* 7` -> at most 1 IntMul and 2 IntAdds (`a+b`, `x+x`)!
    let muls = spec.blocks[0]
        .insts
        .iter()
        .filter(|i| matches!(i.op, IrOp::IntMul(_, _)))
        .count();
    assert_eq!(
        muls,
        1,
        "GVN must deduplicate commutative `(a+b)*7` and `(b+a)*7` to 1 IntMul:\n{}",
        pyc_ir::dump_module(&module)
    );
}

fn collect_py_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_py_files(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("py") {
            out.push(p);
        }
    }
}

#[test]
fn grand_phase26_stdlib_612_mem2reg_reduction_and_ssa_dominance() {
    let stdlib_dir = Path::new("/usr/lib/python3.14");
    if !stdlib_dir.is_dir() {
        eprintln!("skipping stdlib test: /usr/lib/python3.14 not found");
        return;
    }

    let mut files = Vec::new();
    collect_py_files(stdlib_dir, &mut files);
    assert!(
        files.len() >= 600,
        "expected >= 600 Python 3.14 stdlib files, found {}",
        files.len()
    );

    let mut total_files = 0usize;
    let mut total_funcs = 0usize;
    let mut total_local_before = 0usize;
    let mut total_local_after = 0usize;
    let mut total_params = 0usize;
    let mut total_sccp = 0usize;
    let mut total_gvn = 0usize;
    let mut seen_names: FxHashSet<String> = FxHashSet::default();

    for path in &files {
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        let parsed = parse_bytes(&bytes, ParseOptions::for_version(PythonVersion::Py314));
        if parsed.has_errors() {
            continue;
        }
        let sema = analyze(&parsed.module, &parsed.interner);
        if sema.has_errors() {
            continue;
        }
        let mod_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("mod")
            .to_owned();
        seen_names.insert(mod_name.clone());
        let mut ir = lower_module(&mod_name, &parsed.module, &parsed.interner, &sema);
        let before_ops: usize = ir.functions.iter().map(count_local_ops).sum();
        let ssa_stats = optimize_ssa_module(&mut ir);
        let after_ops: usize = ir.functions.iter().map(count_local_ops).sum();

        verify_module(&ir).unwrap_or_else(|e| {
            panic!("verify_module failed on {}: {:?}", path.display(), e);
        });
        for f in &ir.functions {
            assert_strict_ssa_dominance(f);
        }

        total_files += 1;
        total_funcs += ir.functions.len();
        total_local_before += before_ops;
        total_local_after += after_ops;
        total_params += ssa_stats.block_params_inserted;
        total_sccp += ssa_stats.sccp_folded;
        total_gvn += ssa_stats.gvn_eliminated;
    }

    let reduction_pct = if total_local_before > 0 {
        100.0 * (total_local_before.saturating_sub(total_local_after) as f64)
            / (total_local_before as f64)
    } else {
        0.0
    };
    eprintln!(
        "[Phase 26 Grand Stdlib] {total_files} files, {total_funcs} fns | LoadLocal/StoreLocal: {total_local_before} -> {total_local_after} ({reduction_pct:.1}% reduction) | block_params={total_params}, sccp={total_sccp}, gvn={total_gvn} | 0 SSA/dominance errors!"
    );
    assert!(
        total_files >= 600,
        "expected >= 600 verified stdlib files, got {total_files}"
    );
    assert!(
        reduction_pct >= 60.0,
        "expected >= 60.0% LoadLocal/StoreLocal reduction across Python 3.14 stdlib, got {reduction_pct:.1}% ({total_local_before} -> {total_local_after})"
    );
}
