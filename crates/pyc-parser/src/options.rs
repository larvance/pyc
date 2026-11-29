//! Parser configuration options and parsed-module output container.

use pyc_ast::Mod;
use pyc_diagnostics::Diagnostic;
use pyc_lexer::DEFAULT_INT_MAX_STR_DIGITS;
use pyc_source::{Interner, ParseMode, PythonVersion, ValidationLevel};

/// Configuration for [`crate::parse_source`] and [`crate::parse_bytes`].
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct ParseOptions {
    /// Target Python 3.x version (`Py30` through `Py314`).
    pub version: PythonVersion,
    /// Top-level grammar entry point (`Exec`, `Eval`, `Single`, `FuncType`).
    pub mode: ParseMode,
    /// Enable PEP 484 `# type: ...` and `# type: ignore` parsing (Python 3.8+).
    pub type_comments: bool,
    /// Post-parse validation depth (`AstOnly` for `ast.parse` parity, `CompileStrict` for `compile()` parity).
    pub validation: ValidationLevel,
    /// Maximum decimal digits in an integer literal (default `Some(4300)` matching CPython CVE-2020-10735).
    pub int_max_str_digits: Option<usize>,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self {
            version: PythonVersion::LATEST,
            mode: ParseMode::Exec,
            type_comments: false,
            validation: ValidationLevel::AstOnly,
            int_max_str_digits: Some(DEFAULT_INT_MAX_STR_DIGITS),
        }
    }
}

impl ParseOptions {
    /// Creates default options targeting `version`.
    pub const fn for_version(version: PythonVersion) -> Self {
        Self {
            version,
            mode: ParseMode::Exec,
            type_comments: false,
            validation: ValidationLevel::AstOnly,
            int_max_str_digits: Some(DEFAULT_INT_MAX_STR_DIGITS),
        }
    }

    /// Sets the parse mode (`Exec`, `Eval`, `Single`, `FuncType`).
    pub const fn with_mode(mut self, mode: ParseMode) -> Self {
        self.mode = mode;
        self
    }

    /// Enables or disables PEP 484 type comment parsing.
    pub const fn with_type_comments(mut self, enabled: bool) -> Self {
        self.type_comments = enabled;
        self
    }

    /// Sets post-parse validation depth.
    pub const fn with_validation(mut self, validation: ValidationLevel) -> Self {
        self.validation = validation;
        self
    }
}

/// Output of parsing a Python source buffer.
#[derive(Clone, Debug)]
pub struct ParsedModule {
    /// Unified Superset AST root.
    pub module: Mod,
    /// Identifier interner owning all [`pyc_source::SymbolId`]s referenced by `module`.
    pub interner: Interner,
    /// All lexical, syntactic, version-mismatch, and validation diagnostics (errors and warnings).
    pub diagnostics: Vec<Diagnostic>,
}

impl ParsedModule {
    /// Returns `true` if any error-severity diagnostic was emitted.
    pub fn has_errors(&self) -> bool {
        self.diagnostics.iter().any(Diagnostic::is_error)
    }

    /// Iterates over error-severity diagnostics only.
    pub fn errors(&self) -> impl Iterator<Item = &Diagnostic> {
        self.diagnostics.iter().filter(|d| d.is_error())
    }

    /// Iterates over warning-severity diagnostics only.
    pub fn warnings(&self) -> impl Iterator<Item = &Diagnostic> {
        self.diagnostics.iter().filter(|d| d.is_warning())
    }
}
