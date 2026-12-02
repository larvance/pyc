//! LLVM IR and assembly filtering helpers (`--fn`, `--no-decls`).

use std::fmt::Write as _;

use pyc_ir::IrModule;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::config::LlvmFilterOptions;

fn matching_symbols(
    ir_module: &IrModule,
    sym_prefix: &str,
    is_main: bool,
    pat: &str,
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let prefix_dollar = format!("{pat}$");
    for f in &ir_module.functions {
        let sym = format!("{sym_prefix}fn_{}", f.id.0);
        let is_entry = f.id == ir_module.entry;
        let matches_name = f.name == pat
            || f.name.starts_with(&prefix_dollar)
            || sym == pat
            || (is_entry && (pat == "<module>" || pat == "__main__"));
        if matches_name {
            out.push((sym, f.name.clone()));
        }
    }
    if is_main && pat == "main" {
        out.push(("main".to_owned(), "main".to_owned()));
    }
    out
}

/// Filters textual LLVM IR according to `--fn` and `--no-decls`.
pub fn filter_llvm_ir(
    ll_text: &str,
    ir_module: &IrModule,
    sym_prefix: &str,
    is_main: bool,
    filter: &LlvmFilterOptions,
) -> String {
    if filter.fn_filter.is_none() && !filter.strip_decls {
        return ll_text.to_owned();
    }

    if let Some(ref pat) = filter.fn_filter {
        let targets = matching_symbols(ir_module, sym_prefix, is_main, pat);
        if targets.is_empty() {
            return format!(
                "; no functions matched '--fn {pat}' in module '{}'\n",
                ir_module.name
            );
        }
        let target_map: FxHashMap<&str, &str> = targets
            .iter()
            .map(|(s, n)| (s.as_str(), n.as_str()))
            .collect();

        let mut out = String::new();
        if !filter.strip_decls {
            for line in ll_text.lines() {
                if (line.starts_with("; ")
                    && !line.starts_with("; Function Attrs:")
                    && !line.starts_with("; pyc-fn:"))
                    || line.starts_with("target ")
                {
                    out.push_str(line);
                    out.push('\n');
                } else if line.starts_with("define ") {
                    break;
                }
            }
            out.push('\n');
        }

        let mut found: FxHashSet<String> = FxHashSet::default();
        let mut lines = ll_text.lines().peekable();
        while let Some(line) = lines.next() {
            if line.starts_with("define ")
                && let Some(sym) = extract_llvm_define_sym(line)
                && let Some(&py_name) = target_map.get(sym)
            {
                found.insert(sym.to_owned());
                let _ = writeln!(out, "; pyc-fn: {py_name}");
                out.push_str(line);
                out.push('\n');
                for body_line in lines.by_ref() {
                    out.push_str(body_line);
                    out.push('\n');
                    if body_line.trim() == "}" {
                        break;
                    }
                }
                out.push('\n');
            }
        }
        let mut inlined_into_main = false;
        if is_main && (pat == "__main__" || pat == "<module>") && found.is_empty() {
            let mut main_lines = ll_text.lines();
            while let Some(line) = main_lines.next() {
                if line.starts_with("define ") && extract_llvm_define_sym(line) == Some("main") {
                    inlined_into_main = true;
                    let _ = writeln!(out, "; pyc-fn: {pat} (inlined into @main by LLVM -O3)");
                    out.push_str(line);
                    out.push('\n');
                    for body_line in main_lines.by_ref() {
                        out.push_str(body_line);
                        out.push('\n');
                        if body_line.trim() == "}" {
                            break;
                        }
                    }
                    out.push('\n');
                    break;
                }
            }
        }
        if !inlined_into_main {
            for (sym, py_name) in &targets {
                if !found.contains(sym) {
                    let _ = writeln!(
                        out,
                        "; note: '{py_name}' (@{sym}) was inlined or eliminated by LLVM -O3"
                    );
                }
            }
        }
        return out;
    }

    // `--no-decls` without `--fn`: strip `declare ` lines, orphan `; Function Attrs:` lines
    // preceding declarations, and collapse consecutive blank lines cleanly.
    let lines_vec: Vec<&str> = ll_text.lines().collect();
    let mut out = String::with_capacity(ll_text.len());
    let mut prev_blank = false;
    let mut i = 0usize;
    while i < lines_vec.len() {
        let line = lines_vec[i];
        if line.starts_with("declare ") {
            i += 1;
            continue;
        }
        if line.starts_with("; Function Attrs:")
            && lines_vec
                .get(i + 1)
                .is_some_and(|nxt| nxt.starts_with("declare "))
        {
            i += 2;
            continue;
        }
        let is_blank = line.trim().is_empty();
        if is_blank && prev_blank {
            i += 1;
            continue;
        }
        prev_blank = is_blank;
        out.push_str(line);
        out.push('\n');
        i += 1;
    }
    out
}

fn extract_llvm_define_sym(line: &str) -> Option<&str> {
    let at = line.find('@')?;
    let rest = &line[at + 1..];
    let end = rest.find('(')?;
    let raw = &rest[..end];
    Some(raw.trim_matches('"'))
}

/// Filters emitted target assembly according to `--fn`.
pub fn filter_assembly(
    asm_text: &str,
    ir_module: &IrModule,
    sym_prefix: &str,
    is_main: bool,
    filter: &LlvmFilterOptions,
) -> String {
    let Some(ref pat) = filter.fn_filter else {
        return asm_text.to_owned();
    };
    let targets = matching_symbols(ir_module, sym_prefix, is_main, pat);
    if targets.is_empty() {
        return format!(
            "# no functions matched '--fn {pat}' in module '{}'\n",
            ir_module.name
        );
    }
    let target_map: FxHashMap<&str, &str> = targets
        .iter()
        .map(|(s, n)| (s.as_str(), n.as_str()))
        .collect();

    let mut out = String::new();
    let mut found: FxHashSet<String> = FxHashSet::default();
    let mut lines = asm_text.lines().peekable();
    while let Some(line) = lines.next() {
        let code_part = line.split('#').next().unwrap_or(line).trim();
        if let Some(label) = code_part.strip_suffix(':')
            && !label.starts_with('.')
            && let Some(&py_name) = target_map.get(label)
        {
            found.insert(label.to_owned());
            let _ = writeln!(out, "# pyc-fn: {py_name}");
            out.push_str(line);
            out.push('\n');
            while let Some(&next_line) = lines.peek() {
                let nt = next_line.split('#').next().unwrap_or(next_line).trim();
                if nt.starts_with(".size ") || nt.starts_with(".cfi_endproc") {
                    if let Some(l) = lines.next() {
                        out.push_str(l);
                        out.push('\n');
                    }
                    if nt.starts_with(".size ") {
                        break;
                    }
                    continue;
                }
                if !nt.is_empty() && !nt.starts_with('.') && nt.ends_with(':') {
                    break;
                }
                if let Some(l) = lines.next() {
                    out.push_str(l);
                    out.push('\n');
                }
            }
            out.push('\n');
        }
    }
    for (sym, py_name) in &targets {
        if !found.contains(sym) {
            let _ = writeln!(
                out,
                "# note: '{py_name}' ({sym}) was inlined or eliminated by LLVM -O3"
            );
        }
    }
    out
}
