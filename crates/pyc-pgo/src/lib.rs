//! Phase 15 Profile-Guided Optimization (`pyc-pgo`): `.pycprof` profile format,
//! parameter type histograms, branch weight tables, and indirect call-target histograms.

use std::path::Path;

use pyc_ir::IrType;
use rustc_hash::FxHashMap;

/// Observed dynamic type histogram for a function parameter.
#[derive(Copy, Clone, Default, Eq, PartialEq, Debug)]
pub struct TypeHistogram {
    pub int_cnt: u64,
    pub float_cnt: u64,
    pub bool_cnt: u64,
    pub obj_cnt: u64,
    pub other_cnt: u64,
}

impl TypeHistogram {
    pub fn total(self) -> u64 {
        self.int_cnt
            .saturating_add(self.float_cnt)
            .saturating_add(self.bool_cnt)
            .saturating_add(self.obj_cnt)
            .saturating_add(self.other_cnt)
    }

    /// Returns the dominant scalar [`IrType`] (`Int64`, `Float64`, or `Bool`) if the site has
    /// at least `min_samples` observations and the dominant scalar accounts for at least
    /// `min_ratio` (e.g. `0.90`) of all observed calls.
    pub fn dominant_scalar(self, min_samples: u64, min_ratio: f64) -> Option<IrType> {
        let tot = self.total();
        if tot < min_samples {
            return None;
        }
        let thresh = (tot as f64) * min_ratio;
        if (self.int_cnt as f64) >= thresh {
            Some(IrType::Int64)
        } else if (self.float_cnt as f64) >= thresh {
            Some(IrType::Float64)
        } else if (self.bool_cnt as f64) >= thresh {
            Some(IrType::Bool)
        } else {
            None
        }
    }

    pub fn merge(&mut self, other: Self) {
        self.int_cnt = self.int_cnt.saturating_add(other.int_cnt);
        self.float_cnt = self.float_cnt.saturating_add(other.float_cnt);
        self.bool_cnt = self.bool_cnt.saturating_add(other.bool_cnt);
        self.obj_cnt = self.obj_cnt.saturating_add(other.obj_cnt);
        self.other_cnt = self.other_cnt.saturating_add(other.other_cnt);
    }
}

/// Complete profile loaded from a `.pycprof` file produced by an `--instrument` run.
#[derive(Clone, Default, Debug)]
pub struct PgoProfile {
    /// `(fn_name, param_idx) -> TypeHistogram`
    pub param_types: FxHashMap<(String, u32), TypeHistogram>,
    /// `(fn_name, site_id) -> (taken_count, not_taken_count)`
    pub branch_weights: FxHashMap<(String, u32), (u64, u64)>,
    /// `(fn_name, site_id) -> Vec<(target_fn_name, call_count)>` (sorted descending by count)
    pub call_targets: FxHashMap<(String, u32), Vec<(String, u64)>>,
}

impl PgoProfile {
    /// Loads a `.pycprof` file from disk.
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read PGO profile {}: {e}", path.display()))?;
        Self::parse_str(&text)
    }

    /// Saves this profile to disk in deterministic `.pycprof` v1 format.
    pub fn save_file(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, self.to_text())
            .map_err(|e| format!("failed to write PGO profile {}: {e}", path.display()))
    }

    /// Returns the dominant hot call target name at `(fn_name, site_id)` if observed >= `min_samples`
    /// times and accounting for >= `min_ratio` of dynamic calls at that site.
    pub fn dominant_call_target(
        &self,
        fn_name: &str,
        site_id: u32,
        min_samples: u64,
        min_ratio: f64,
    ) -> Option<&str> {
        let entries = self.call_targets.get(&(fn_name.to_owned(), site_id))?;
        let total: u64 = entries.iter().map(|(_, c)| *c).sum();
        if total < min_samples {
            return None;
        }
        let (top_name, top_cnt) = entries.first()?;
        if (*top_cnt as f64) >= (total as f64) * min_ratio {
            Some(top_name.as_str())
        } else {
            None
        }
    }

    /// Parses `.pycprof` v1 textual format.
    pub fn parse_str(text: &str) -> Result<Self, String> {
        let mut prof = Self::default();
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with("PYCPROF") {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            match parts.first().copied() {
                Some("PARAM") if parts.len() == 8 => {
                    let fn_name = parts[1].to_owned();
                    let param_idx: u32 = parts[2]
                        .parse()
                        .map_err(|_| format!("line {}: invalid param_idx", line_no + 1))?;
                    let hist = TypeHistogram {
                        int_cnt: parts[3].parse().unwrap_or(0),
                        float_cnt: parts[4].parse().unwrap_or(0),
                        bool_cnt: parts[5].parse().unwrap_or(0),
                        obj_cnt: parts[6].parse().unwrap_or(0),
                        other_cnt: parts[7].parse().unwrap_or(0),
                    };
                    prof.param_types
                        .entry((fn_name, param_idx))
                        .or_default()
                        .merge(hist);
                }
                Some("BRANCH") if parts.len() == 5 => {
                    let fn_name = parts[1].to_owned();
                    let site_id: u32 = parts[2]
                        .parse()
                        .map_err(|_| format!("line {}: invalid site_id", line_no + 1))?;
                    let taken: u64 = parts[3].parse().unwrap_or(0);
                    let not_taken: u64 = parts[4].parse().unwrap_or(0);
                    let entry = prof
                        .branch_weights
                        .entry((fn_name, site_id))
                        .or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(taken);
                    entry.1 = entry.1.saturating_add(not_taken);
                }
                Some("CALL") if parts.len() == 5 => {
                    let fn_name = parts[1].to_owned();
                    let site_id: u32 = parts[2]
                        .parse()
                        .map_err(|_| format!("line {}: invalid call site_id", line_no + 1))?;
                    let target = parts[3].to_owned();
                    let count: u64 = parts[4].parse().unwrap_or(0);
                    let list = prof.call_targets.entry((fn_name, site_id)).or_default();
                    if let Some((_, existing)) = list.iter_mut().find(|(t, _)| *t == target) {
                        *existing = existing.saturating_add(count);
                    } else {
                        list.push((target, count));
                    }
                }
                _ => {
                    return Err(format!(
                        "line {}: unrecognized PYCPROF record: {line}",
                        line_no + 1
                    ));
                }
            }
        }
        for entries in prof.call_targets.values_mut() {
            entries.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
        }
        Ok(prof)
    }

    /// Serializes this profile into deterministic `.pycprof` v1 text.
    pub fn to_text(&self) -> String {
        let mut out = String::from("PYCPROF v1\n");

        let mut params: Vec<_> = self.param_types.iter().collect();
        params.sort_by_key(|(a, _)| *a);
        for ((fn_name, param_idx), h) in params {
            out.push_str(&format!(
                "PARAM\t{fn_name}\t{param_idx}\t{}\t{}\t{}\t{}\t{}\n",
                h.int_cnt, h.float_cnt, h.bool_cnt, h.obj_cnt, h.other_cnt
            ));
        }

        let mut branches: Vec<_> = self.branch_weights.iter().collect();
        branches.sort_by_key(|(a, _)| *a);
        for ((fn_name, site_id), (t, f)) in branches {
            out.push_str(&format!("BRANCH\t{fn_name}\t{site_id}\t{t}\t{f}\n"));
        }

        let mut calls: Vec<_> = self.call_targets.iter().collect();
        calls.sort_by_key(|(a, _)| *a);
        for ((fn_name, site_id), targets) in calls {
            let mut sorted = targets.clone();
            sorted.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
            for (target, cnt) in sorted {
                out.push_str(&format!("CALL\t{fn_name}\t{site_id}\t{target}\t{cnt}\n"));
            }
        }
        out
    }
}
