//! Plain-text, Clang/rustc-style diagnostic snippet renderer.

use std::fmt::Write;

use pyc_source::LineIndex;

use crate::{Diagnostic, Severity, WarningKind};

/// Renders a [`Diagnostic`] with 1-based line/column coordinates, source context, and carets.
pub fn render_diagnostic(
    diag: &Diagnostic,
    filename: &str,
    source: &str,
    line_index: &LineIndex,
) -> String {
    let mut out = String::new();
    let level = match diag.severity {
        Severity::Error => "error",
        Severity::Warning => match diag.warning_kind {
            Some(WarningKind::DeprecationWarning) => "deprecation warning",
            _ => "warning",
        },
    };

    let start_lc = line_index.line_col(diag.primary_span.start());
    let end_lc = line_index.line_col(diag.primary_span.end());
    let _ = writeln!(out, "{level}[{}]: {}", diag.code, diag.message);
    let _ = writeln!(
        out,
        "  --> {}:{}:{}",
        filename,
        start_lc.line,
        start_lc.col.saturating_add(1)
    );

    let line_num_width = end_lc.line.to_string().len().max(1);
    let gutter_pad = " ".repeat(line_num_width);

    if let Some(line_text) = line_index.line_text(start_lc.line, source) {
        let _ = writeln!(out, "{gutter_pad} |");
        let _ = writeln!(
            out,
            "{:>width$} | {line_text}",
            start_lc.line,
            width = line_num_width
        );

        // Compute visual caret offset/width in Unicode scalar columns for readable alignment.
        let line_start = line_index
            .line_start(start_lc.line)
            .map(|s| s.to_usize())
            .unwrap_or(0);
        let rel_start = diag
            .primary_span
            .start()
            .to_usize()
            .saturating_sub(line_start)
            .min(line_text.len());
        let rel_end = if end_lc.line == start_lc.line {
            diag.primary_span
                .end()
                .to_usize()
                .saturating_sub(line_start)
                .min(line_text.len())
        } else {
            line_text.len()
        };

        let prefix_chars = safe_floor_slice(line_text, rel_start).chars().count();
        let span_chars = safe_floor_slice(line_text, rel_end)
            .chars()
            .count()
            .saturating_sub(prefix_chars)
            .max(1);

        let spaces = " ".repeat(prefix_chars);
        let carets = "^".repeat(span_chars);
        let _ = writeln!(out, "{gutter_pad} | {spaces}{carets}");
    }

    for label in &diag.secondary_labels {
        let lc = line_index.line_col(label.range.start());
        if let Some(msg) = &label.message {
            let _ = writeln!(
                out,
                "{gutter_pad} = note ({}:{}:{}): {msg}",
                filename,
                lc.line,
                lc.col.saturating_add(1)
            );
        }
    }

    if let Some(help) = &diag.help {
        let _ = writeln!(out, "{gutter_pad} = help: {help}");
    }

    out
}

fn safe_floor_slice(s: &str, mut byte_idx: usize) -> &str {
    byte_idx = byte_idx.min(s.len());
    while byte_idx > 0 && !s.is_char_boundary(byte_idx) {
        byte_idx -= 1;
    }
    s.get(..byte_idx).unwrap_or("")
}
