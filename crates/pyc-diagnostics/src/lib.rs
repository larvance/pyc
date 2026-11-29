//! Structured diagnostics for the `pyc` frontend.

pub mod render;

use std::fmt;

use pyc_source::{PythonVersion, TextRange};

pub use render::render_diagnostic;

/// Diagnostic severity level.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum Severity {
    /// Hard syntax, indentation, encoding, or compile-time error.
    Error,
    /// Non-fatal warning (`SyntaxWarning` or `DeprecationWarning`).
    Warning,
}

/// Python warning category corresponding to a [`Severity::Warning`] diagnostic.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum WarningKind {
    /// Python `SyntaxWarning` (e.g. invalid escape in 3.12+, `1and 2`, PEP 765 `return` in `finally`).
    SyntaxWarning,
    /// Python `DeprecationWarning` (e.g. invalid escape in 3.6–3.11, `yield` in comprehension in 3.7).
    DeprecationWarning,
}

/// Stable diagnostic error/warning code.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum DiagnosticCode {
    /// Source decoding / encoding / BOM / NUL byte error.
    EncodingError,
    /// Lexical error (unterminated string, invalid number, non-printable char, invalid token).
    LexError,
    /// Indentation error (`IndentationError`).
    IndentationError,
    /// Inconsistent tab/space indentation (`TabError`).
    TabError,
    /// Syntax error during parsing (`SyntaxError`).
    SyntaxError,
    /// Valid modern Python syntax rejected by the selected target [`PythonVersion`].
    UnsupportedSyntax,
    /// Hard nesting/recursion limit exceeded (`MAXINDENT`, `MAXLEVEL`, `MAXFSTRINGLEVEL`, `MAX_RECURSION_DEPTH`).
    LimitExceeded,
    /// Post-parse compile-level syntax violation (`ValidationLevel::CompileStrict`).
    CompileSyntaxError,
    /// Invalid escape sequence warning.
    InvalidEscapeSequence,
    /// Numeric literal immediately followed by keyword (`1and 2`).
    InvalidNumericLiteralWarning,
    /// PEP 765 control flow exiting `finally` block (3.14+).
    ControlFlowInFinallyWarning,
    /// Python 3.7 `yield` in comprehension warning.
    YieldInComprehensionWarning,
}

impl DiagnosticCode {
    /// Returns a compact, stable code string (e.g. `"E0001"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EncodingError => "E0001",
            Self::LexError => "E0002",
            Self::IndentationError => "E0003",
            Self::TabError => "E0004",
            Self::SyntaxError => "E0005",
            Self::UnsupportedSyntax => "E0006",
            Self::LimitExceeded => "E0007",
            Self::CompileSyntaxError => "E0008",
            Self::InvalidEscapeSequence => "W0001",
            Self::InvalidNumericLiteralWarning => "W0002",
            Self::ControlFlowInFinallyWarning => "W0003",
            Self::YieldInComprehensionWarning => "W0004",
        }
    }
}

impl fmt::Display for DiagnosticCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A secondary span annotation attached to a [`Diagnostic`].
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct Label {
    /// Highlighted source span.
    pub range: TextRange,
    /// Optional explanatory text.
    pub message: Option<String>,
}

impl Label {
    /// Creates a secondary label with a message.
    pub fn new(range: TextRange, message: impl Into<String>) -> Self {
        Self {
            range,
            message: Some(message.into()),
        }
    }
}

/// A structured compiler diagnostic emitted by the lexer, parser, or validator.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct Diagnostic {
    /// Error or warning severity.
    pub severity: Severity,
    /// Specific Python warning category when `severity == Severity::Warning`.
    pub warning_kind: Option<WarningKind>,
    /// Stable diagnostic code.
    pub code: DiagnosticCode,
    /// Concise primary message.
    pub message: String,
    /// Primary byte span in the source file.
    pub primary_span: TextRange,
    /// Optional secondary source labels (e.g., matching opening delimiter or prior definition).
    pub secondary_labels: Vec<Label>,
    /// Optional actionable help hint.
    pub help: Option<String>,
    /// Minimum Python version required when `code == DiagnosticCode::UnsupportedSyntax`.
    pub min_version: Option<PythonVersion>,
}

impl Diagnostic {
    /// Creates a new error diagnostic.
    pub fn error(
        code: DiagnosticCode,
        message: impl Into<String>,
        primary_span: TextRange,
    ) -> Self {
        Self {
            severity: Severity::Error,
            warning_kind: None,
            code,
            message: message.into(),
            primary_span,
            secondary_labels: Vec::new(),
            help: None,
            min_version: None,
        }
    }

    /// Creates a `SyntaxWarning` diagnostic.
    pub fn syntax_warning(
        code: DiagnosticCode,
        message: impl Into<String>,
        primary_span: TextRange,
    ) -> Self {
        Self {
            severity: Severity::Warning,
            warning_kind: Some(WarningKind::SyntaxWarning),
            code,
            message: message.into(),
            primary_span,
            secondary_labels: Vec::new(),
            help: None,
            min_version: None,
        }
    }

    /// Creates a `DeprecationWarning` diagnostic.
    pub fn deprecation_warning(
        code: DiagnosticCode,
        message: impl Into<String>,
        primary_span: TextRange,
    ) -> Self {
        Self {
            severity: Severity::Warning,
            warning_kind: Some(WarningKind::DeprecationWarning),
            code,
            message: message.into(),
            primary_span,
            secondary_labels: Vec::new(),
            help: None,
            min_version: None,
        }
    }

    /// Creates a structured version-mismatch error for a construct requiring `min_version`.
    pub fn version_mismatch(
        feature: &str,
        min_version: PythonVersion,
        target_version: PythonVersion,
        primary_span: TextRange,
    ) -> Self {
        Self {
            severity: Severity::Error,
            warning_kind: None,
            code: DiagnosticCode::UnsupportedSyntax,
            message: format!(
                "{feature} requires Python {min_version}+ (targeting Python {target_version})"
            ),
            primary_span,
            secondary_labels: Vec::new(),
            help: Some(format!(
                "target Python {min_version} or newer to use this syntax"
            )),
            min_version: Some(min_version),
        }
    }

    /// Attaches a secondary label.
    pub fn with_label(mut self, range: TextRange, message: impl Into<String>) -> Self {
        self.secondary_labels.push(Label::new(range, message));
        self
    }

    /// Attaches a help message.
    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    /// Returns `true` if this diagnostic is an error.
    #[inline]
    pub const fn is_error(&self) -> bool {
        matches!(self.severity, Severity::Error)
    }

    /// Returns `true` if this diagnostic is a warning.
    #[inline]
    pub const fn is_warning(&self) -> bool {
        matches!(self.severity, Severity::Warning)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyc_source::{LineIndex, TextSize};

    #[test]
    fn render_version_mismatch_diagnostic() {
        let src = "if (x := 1):\n    pass\n";
        let idx = LineIndex::new(src);
        let diag = Diagnostic::version_mismatch(
            "Assignment expression ':='",
            PythonVersion::Py38,
            PythonVersion::Py37,
            TextRange::new(TextSize::new(4), TextSize::new(10)),
        );
        let rendered = render_diagnostic(&diag, "example.py", src, &idx);
        assert!(rendered.contains(
            "error[E0006]: Assignment expression ':=' requires Python 3.8+ (targeting Python 3.7)"
        ));
        assert!(rendered.contains("example.py:1:5"));
        assert!(rendered.contains("if (x := 1):"));
        assert!(rendered.contains("^^^^^^"));
        assert!(rendered.contains("help: target Python 3.8 or newer"));
    }

    #[test]
    fn render_handles_eof_and_empty_source_without_panicking() {
        let src = "";
        let idx = LineIndex::new(src);
        let diag = Diagnostic::error(
            DiagnosticCode::SyntaxError,
            "unexpected EOF",
            TextRange::ZERO,
        );
        let rendered = render_diagnostic(&diag, "<stdin>", src, &idx);
        assert!(rendered.contains("error[E0005]: unexpected EOF"));
        assert!(rendered.contains("<stdin>:1:1"));
    }
}
