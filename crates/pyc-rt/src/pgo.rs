//! Phase 15 Runtime PGO Collector (`crates/pyc-rt/src/pgo.rs`).
//!
//! Records dynamic parameter type histograms, branch taken/not-taken counts, and indirect
//! `CallDyn` target histograms during `--instrument` runs, flushing a `.pycprof` v1 file on exit.

use std::sync::{Mutex, OnceLock};

use rustc_hash::FxHashMap;

use crate::heap::PyObject;
use crate::val::PyVal;

#[derive(Default)]
struct PgoCollector {
    output_path: Option<String>,
    /// `(fn_name, param_idx) -> [int, float, bool, obj, other]`
    params: FxHashMap<(String, u32), [u64; 5]>,
    /// `(fn_name, site_id) -> (taken, not_taken)`
    branches: FxHashMap<(String, u32), (u64, u64)>,
    /// `(fn_name, site_id, target_name) -> count`
    calls: FxHashMap<(String, u32, String), u64>,
}

static PGO_STATE: OnceLock<Mutex<PgoCollector>> = OnceLock::new();

fn pgo_lock() -> &'static Mutex<PgoCollector> {
    PGO_STATE.get_or_init(|| Mutex::new(PgoCollector::default()))
}

/// Initializes PGO profile collection with output path (called at start of `--instrument` binary).
pub fn init_pgo(path: &str) {
    if let Ok(mut guard) = pgo_lock().lock() {
        guard.output_path = Some(path.to_owned());
        guard.params.clear();
        guard.branches.clear();
        guard.calls.clear();
    }
}

/// Records the runtime type bucket of `val` for `(fn_name, param_idx)`.
pub fn record_param(fn_name: &str, param_idx: u32, val: PyVal) {
    let bucket: usize = if val.as_inline_int().is_some() {
        0
    } else if val.is_float() {
        1
    } else if val.as_bool().is_some() {
        2
    } else if let Some(id) = val.as_obj() {
        let is_big =
            crate::arena::with_obj(id, |o| matches!(o, PyObject::BigInt(_))).unwrap_or(false);
        if is_big { 0 } else { 3 }
    } else {
        4
    };

    if let Ok(mut guard) = pgo_lock().lock() {
        let entry = guard
            .params
            .entry((fn_name.to_owned(), param_idx))
            .or_insert([0; 5]);
        entry[bucket] = entry[bucket].saturating_add(1);
    }
}

/// Records a branch outcome (`taken != 0`) at `(fn_name, site_id)`.
pub fn record_branch(fn_name: &str, site_id: u32, taken: bool) {
    if let Ok(mut guard) = pgo_lock().lock() {
        let entry = guard
            .branches
            .entry((fn_name.to_owned(), site_id))
            .or_insert((0, 0));
        if taken {
            entry.0 = entry.0.saturating_add(1);
        } else {
            entry.1 = entry.1.saturating_add(1);
        }
    }
}

/// Records the runtime callee target name at an indirect `CallDyn` site `(fn_name, site_id)`.
pub fn record_call(fn_name: &str, site_id: u32, callee: PyVal) {
    let target_name = (|| {
        let id = callee.as_obj()?;
        (crate::arena::with_obj(id, |__o| match __o {
            PyObject::Func(f) => Some(f.name.clone()),
            PyObject::BuiltinFn(b) => Some(format!("{b:?}")),
            PyObject::Class(c) => Some(c.name.clone()),
            _ => None,
        }))
        .flatten()
    })();
    let Some(tname) = target_name else {
        return;
    };
    if let Ok(mut guard) = pgo_lock().lock() {
        let entry = guard
            .calls
            .entry((fn_name.to_owned(), site_id, tname))
            .or_insert(0);
        *entry = entry.saturating_add(1);
    }
}

/// Flushes collected PGO profile to disk (no-op if PGO instrumentation is inactive).
pub fn flush_pgo() {
    let Ok(guard) = pgo_lock().lock() else {
        return;
    };
    let Some(path) = guard.output_path.as_deref() else {
        return;
    };
    let mut out = String::from("PYCPROF v1\n");

    let mut params: Vec<_> = guard.params.iter().collect();
    params.sort_by_key(|(a, _)| *a);
    for ((fn_name, param_idx), c) in params {
        out.push_str(&format!(
            "PARAM\t{fn_name}\t{param_idx}\t{}\t{}\t{}\t{}\t{}\n",
            c[0], c[1], c[2], c[3], c[4]
        ));
    }

    let mut branches: Vec<_> = guard.branches.iter().collect();
    branches.sort_by_key(|(a, _)| *a);
    for ((fn_name, site_id), (t, f)) in branches {
        out.push_str(&format!("BRANCH\t{fn_name}\t{site_id}\t{t}\t{f}\n"));
    }

    let mut calls: Vec<_> = guard.calls.iter().collect();
    calls.sort_by_key(|(a, _)| *a);
    for ((fn_name, site_id, target), cnt) in calls {
        out.push_str(&format!("CALL\t{fn_name}\t{site_id}\t{target}\t{cnt}\n"));
    }

    let _ = std::fs::write(path, out);
}
