//! Flag-driven optimization tiers, per-heuristic feature toggles, and compile-time
//! sure-error diagnostics configuration (`OptConfig`).

use std::fmt;

/// Progressive compiler optimization tier (`--opt-tier=0|1|2|3`).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default)]
pub enum OptTier {
    /// Tier 0 (`--opt-tier=0` / `--no-opt`): raw lowered IR, no optimization passes.
    None = 0,
    /// Tier 1 (`--opt-tier=1` / default): standard `pyc` optimization pipeline unchanged.
    #[default]
    Default = 1,
    /// Tier 2 (`--opt-tier=2` / `--opt-heuristics`): Tier 1 + all 5 sound heuristic families
    /// (`global_opt`, `const_eval`, `container_sroa`, `fast_builtins`, `clean_codegen`).
    Aggressive = 2,
    /// Tier 3 (`--opt-tier=3` / `--opt=max`): Tier 2 + `--fast-i64`, expanded inline budgets,
    /// and aggressive pure-leaf frame elision.
    Max = 3,
}

impl OptTier {
    /// Parses a CLI tier string (`0`/`none`, `1`/`default`, `2`/`aggressive`, `3`/`max`).
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s {
            "0" | "none" => Ok(Self::None),
            "1" | "default" | "standard" => Ok(Self::Default),
            "2" | "aggressive" | "heuristics" => Ok(Self::Aggressive),
            "3" | "max" => Ok(Self::Max),
            other => Err(format!(
                "invalid --opt-tier '{other}' (expected 0|1|2|3 or none|default|aggressive|max)"
            )),
        }
    }
}

/// Compile-time sure error reporting policy (`--static-errors=off|warn|error`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub enum StaticErrorMode {
    /// Default: zero compile-time error diagnostics; preserve dynamic CPython runtime exceptions.
    #[default]
    Off,
    /// Emit warnings on stderr for mathematically proven uncaught built-in errors and keep compiling.
    Warn,
    /// Emit errors and abort compilation whenever any mathematically proven uncaught built-in error exists.
    Error,
}

impl StaticErrorMode {
    /// Parses a CLI mode string (`off`, `warn`, `error`).
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s {
            "off" | "none" => Ok(Self::Off),
            "warn" | "warning" => Ok(Self::Warn),
            "error" | "deny" | "strict" => Ok(Self::Error),
            other => Err(format!(
                "invalid --static-errors '{other}' (expected off|warn|error)"
            )),
        }
    }
}

/// Single mathematically proven uncaught built-in error discovered at compile time.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct StaticDiagnostic {
    /// Stable diagnostic code (`4001`..`4006`; formatted as `W4001` or `E4001`).
    pub code: u16,
    /// Python built-in exception class (`TypeError`, `ZeroDivisionError`, `IndexError`, `KeyError`, `NameError`).
    pub exc_type: String,
    /// Exact CPython-compatible error message.
    pub message: String,
    /// 1-based source line number where the error occurs.
    pub line: u32,
    /// Enclosing Python function name (`<module>` for module top-level).
    pub func_name: String,
    /// `true` if unconditionally reachable from module/function entry.
    pub unconditional: bool,
}

impl StaticDiagnostic {
    /// Formats this diagnostic as a `warning[W400X]` or `error[E400X]` compiler line.
    pub fn format_with_file(&self, file_name: &str, as_error: bool) -> String {
        let (sev, prefix) = if as_error {
            ("error", 'E')
        } else {
            ("warning", 'W')
        };
        format!(
            "{sev}[{prefix}{}]: guaranteed {} at {}:{}: {}",
            self.code, self.exc_type, file_name, self.line, self.message
        )
    }
}

impl fmt::Display for StaticDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "guaranteed {} in {} at line {}: {}",
            self.exc_type, self.func_name, self.line, self.message
        )
    }
}

/// Complete composable optimization & static-error-checking configuration.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct OptConfig {
    /// Base optimization tier preset (`Default` preserves current `pyc` pipeline unchanged).
    pub tier: OptTier,
    /// Whole-module global forwarding, constant global propagation, lambda devirt, epoch fold, dead StoreGlobal DCE.
    pub global_opt: bool,
    /// Abstract compile-time constant & type-tag evaluation + `RaiseStatic` folding.
    pub const_eval: bool,
    /// Tuple/list unpacking SROA, `<module>` value-class SROA, closure cell unboxing, tail branch & CheckExc fold.
    pub container_sroa: bool,
    /// Unshadowed `FastPrint`, N-arg `min`/`max`, constant scalar coercions.
    pub fast_builtins: bool,
    /// 3-state static line lattice, precise temp-frame & `drain_temps` elision, dead function/thunk pruning.
    pub clean_codegen: bool,
    /// Opt-in unchecked wrapping 64-bit integer arithmetic (`--fast-i64`, enabled at Tier 3).
    pub fast_i64: bool,
    /// Expanded function inlining budgets (`160` insts / `4` rounds, enabled at Tier 3).
    pub aggressive_inline: bool,
    /// Orthogonal compile-time sure-error detection mode (`Off` by default).
    pub static_errors: StaticErrorMode,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self::from_tier(OptTier::Default)
    }
}

impl OptConfig {
    /// Constructs an [`OptConfig`] initialized to all defaults of `tier`.
    pub const fn from_tier(tier: OptTier) -> Self {
        match tier {
            OptTier::None | OptTier::Default => Self {
                tier,
                global_opt: false,
                const_eval: false,
                container_sroa: false,
                fast_builtins: false,
                clean_codegen: false,
                fast_i64: false,
                aggressive_inline: false,
                static_errors: StaticErrorMode::Off,
            },
            OptTier::Aggressive => Self {
                tier,
                global_opt: true,
                const_eval: true,
                container_sroa: true,
                fast_builtins: true,
                clean_codegen: true,
                fast_i64: false,
                aggressive_inline: false,
                static_errors: StaticErrorMode::Off,
            },
            OptTier::Max => Self {
                tier,
                global_opt: true,
                const_eval: true,
                container_sroa: true,
                fast_builtins: true,
                clean_codegen: true,
                fast_i64: true,
                aggressive_inline: true,
                static_errors: StaticErrorMode::Off,
            },
        }
    }

    /// Applies `tier` while preserving any already-configured `static_errors` policy.
    pub fn apply_tier(&mut self, tier: OptTier) {
        let se = self.static_errors;
        *self = Self::from_tier(tier);
        self.static_errors = se;
    }

    /// Returns `true` if any Tier 2+ heuristic optimization flag is enabled.
    #[inline]
    pub const fn any_heuristics_enabled(&self) -> bool {
        self.global_opt
            || self.const_eval
            || self.container_sroa
            || self.fast_builtins
            || self.clean_codegen
            || self.aggressive_inline
    }
}
