//! Python 3.0 through 3.14 target version definitions, parse modes, and capability predicates.

use std::fmt;
use std::str::FromStr;

/// Target Python 3.x minor release supported by the `pyc` frontend.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
#[repr(u8)]
pub enum PythonVersion {
    /// Python 3.0
    Py30 = 0,
    /// Python 3.1
    Py31 = 1,
    /// Python 3.2
    Py32 = 2,
    /// Python 3.3
    Py33 = 3,
    /// Python 3.4
    Py34 = 4,
    /// Python 3.5
    Py35 = 5,
    /// Python 3.6
    Py36 = 6,
    /// Python 3.7
    Py37 = 7,
    /// Python 3.8
    Py38 = 8,
    /// Python 3.9
    Py39 = 9,
    /// Python 3.10
    Py310 = 10,
    /// Python 3.11
    Py311 = 11,
    /// Python 3.12
    Py312 = 12,
    /// Python 3.13
    Py313 = 13,
    /// Python 3.14
    Py314 = 14,
}

/// How `async` and `await` are tokenized for a given Python version.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum AsyncKeywordMode {
    /// Python 3.0–3.4: `async` and `await` are ordinary identifiers.
    Identifier,
    /// Python 3.5–3.6: contextual tokenizer state machine inside `async def`.
    Contextual35_36,
    /// Python 3.7+: `async` and `await` are unconditional hard keywords.
    HardKeyword,
}

/// Top-level grammar entry point matching CPython's `Py_file_input` / `eval` / `single` / `func_type`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub enum ParseMode {
    /// Module / file input (`ast.parse(..., mode="exec")`).
    #[default]
    Exec,
    /// Single expression (`ast.parse(..., mode="eval")`).
    Eval,
    /// Single interactive statement (`ast.parse(..., mode="single")`).
    Single,
    /// PEP 484 function type comment (`ast.parse(..., mode="func_type")`).
    FuncType,
}

/// Depth of post-parse syntax validation.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub enum ValidationLevel {
    /// Exact parity with CPython `ast.parse(...)`.
    #[default]
    AstOnly,
    /// Full compiler parity with CPython `compile(...)` (includes scope/control-flow/comprehension checks).
    CompileStrict,
}

/// Error returned when parsing a `PythonVersion` string fails.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct ParsePythonVersionError {
    input: String,
}

impl fmt::Display for ParsePythonVersionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unsupported Python version '{}' (expected 3.0 through 3.14)",
            self.input
        )
    }
}

impl std::error::Error for ParsePythonVersionError {}

impl Default for PythonVersion {
    #[inline]
    fn default() -> Self {
        Self::LATEST
    }
}

impl PythonVersion {
    /// Latest supported Python version (3.14).
    pub const LATEST: Self = Self::Py314;

    /// Earliest supported Python version (3.0).
    pub const EARLIEST: Self = Self::Py30;

    /// All supported versions in ascending order.
    pub const ALL: [Self; 15] = [
        Self::Py30,
        Self::Py31,
        Self::Py32,
        Self::Py33,
        Self::Py34,
        Self::Py35,
        Self::Py36,
        Self::Py37,
        Self::Py38,
        Self::Py39,
        Self::Py310,
        Self::Py311,
        Self::Py312,
        Self::Py313,
        Self::Py314,
    ];

    /// Creates a `PythonVersion` from `(major, minor)`.
    #[inline]
    pub const fn from_tuple(major: u8, minor: u8) -> Option<Self> {
        if major != 3 {
            return None;
        }
        match minor {
            0 => Some(Self::Py30),
            1 => Some(Self::Py31),
            2 => Some(Self::Py32),
            3 => Some(Self::Py33),
            4 => Some(Self::Py34),
            5 => Some(Self::Py35),
            6 => Some(Self::Py36),
            7 => Some(Self::Py37),
            8 => Some(Self::Py38),
            9 => Some(Self::Py39),
            10 => Some(Self::Py310),
            11 => Some(Self::Py311),
            12 => Some(Self::Py312),
            13 => Some(Self::Py313),
            14 => Some(Self::Py314),
            _ => None,
        }
    }

    /// Major version (always 3).
    #[inline]
    pub const fn major(self) -> u8 {
        3
    }

    /// Minor version (`0..=14`).
    #[inline]
    pub const fn minor(self) -> u8 {
        self as u8
    }

    /// Returns `(3, minor)`.
    #[inline]
    pub const fn as_tuple(self) -> (u8, u8) {
        (3, self.minor())
    }

    /// Lexing strategy for `async` and `await`.
    #[inline]
    pub const fn async_keyword_mode(self) -> AsyncKeywordMode {
        match self {
            Self::Py30 | Self::Py31 | Self::Py32 | Self::Py33 | Self::Py34 => {
                AsyncKeywordMode::Identifier
            }
            Self::Py35 | Self::Py36 => AsyncKeywordMode::Contextual35_36,
            _ => AsyncKeywordMode::HardKeyword,
        }
    }

    /// PEP 401: `from __future__ import barry_as_FLUFL` (3.1+).
    #[inline]
    pub const fn supports_barry_as_flufl(self) -> bool {
        self.minor() >= 1
    }

    /// Multiple context managers in a single `with` statement (3.1+).
    #[inline]
    pub const fn supports_multi_item_with(self) -> bool {
        self.minor() >= 1
    }

    /// PEP 414: `u"..."` / `U"..."` string prefix restored in 3.3+.
    #[inline]
    pub const fn supports_u_string_prefix(self) -> bool {
        self.minor() >= 3
    }

    /// bpo-13748: `rb"..."` bytes prefix order added in 3.3+.
    #[inline]
    pub const fn supports_rb_string_prefix(self) -> bool {
        self.minor() >= 3
    }

    /// PEP 380: `yield from expr` (3.3+).
    #[inline]
    pub const fn supports_yield_from(self) -> bool {
        self.minor() >= 3
    }

    /// PEP 492: `async def`, `async for`, `async with`, `await` (3.5+).
    #[inline]
    pub const fn supports_async_await(self) -> bool {
        self.minor() >= 5
    }

    /// PEP 465: `@` and `@=` matrix multiplication operators (3.5+).
    #[inline]
    pub const fn supports_matmul(self) -> bool {
        self.minor() >= 5
    }

    /// PEP 448: additional unpacking generalizations (3.5+).
    #[inline]
    pub const fn supports_pep448_unpacking(self) -> bool {
        self.minor() >= 5
    }

    /// PEP 498: formatted string literals `f"..."` (3.6+).
    #[inline]
    pub const fn supports_f_strings(self) -> bool {
        self.minor() >= 6
    }

    /// PEP 515: underscores in numeric literals `1_000` (3.6+).
    #[inline]
    pub const fn supports_numeric_underscores(self) -> bool {
        self.minor() >= 6
    }

    /// PEP 526: variable annotations `x: T = v` (3.6+).
    #[inline]
    pub const fn supports_variable_annotations(self) -> bool {
        self.minor() >= 6
    }

    /// PEP 530: asynchronous comprehensions (3.6+).
    #[inline]
    pub const fn supports_async_comprehensions(self) -> bool {
        self.minor() >= 6
    }

    /// bpo-9232: trailing comma after `*args`, keyword-only params, or `**kwargs` (3.6+).
    #[inline]
    pub const fn supports_trailing_comma_after_varargs(self) -> bool {
        self.minor() >= 6
    }

    /// PEP 525: `yield` inside `async def` (3.6+).
    #[inline]
    pub const fn supports_yield_in_async_def(self) -> bool {
        self.minor() >= 6
    }

    /// `async` and `await` as hard keywords everywhere (3.7+).
    #[inline]
    pub const fn supports_hard_async_await(self) -> bool {
        self.minor() >= 7
    }

    /// PEP 563: `from __future__ import annotations` (3.7+).
    #[inline]
    pub const fn supports_future_annotations(self) -> bool {
        self.minor() >= 7
    }

    /// PEP 572: assignment expressions `:=` (3.8+).
    #[inline]
    pub const fn supports_walrus(self) -> bool {
        self.minor() >= 8
    }

    /// PEP 570: positional-only parameter separator `/` (3.8+).
    #[inline]
    pub const fn supports_positional_only_params(self) -> bool {
        self.minor() >= 8
    }

    /// bpo-36817: f-string `=` debug specifier `f"{x=}"` (3.8+).
    #[inline]
    pub const fn supports_fstring_debug_equals(self) -> bool {
        self.minor() >= 8
    }

    /// bpo-32117: iterable unpacking in `return *a, b` and `yield *a, b` (3.8+).
    #[inline]
    pub const fn supports_unpacking_in_return_yield(self) -> bool {
        self.minor() >= 8
    }

    /// 3.8+: `annassign` RHS allows unparenthesized tuples, starred expressions, and `yield`.
    #[inline]
    pub const fn supports_broad_annassign_rhs(self) -> bool {
        self.minor() >= 8
    }

    /// PEP 484: `TYPE_COMMENT` / `TYPE_IGNORE` / `func_type` parsing (3.8+).
    #[inline]
    pub const fn supports_type_comments(self) -> bool {
        self.minor() >= 8
    }

    /// bpo-32489: `continue` allowed inside `finally` (3.8+).
    #[inline]
    pub const fn supports_continue_in_finally(self) -> bool {
        self.minor() >= 8
    }

    /// bpo-34602: `yield` / `yield from` forbidden in comprehensions (3.8+; warning in 3.7).
    #[inline]
    pub const fn forbids_yield_in_comprehensions(self) -> bool {
        self.minor() >= 8
    }

    /// PEP 614: arbitrary `@named_expression` decorators (3.9+).
    #[inline]
    pub const fn supports_arbitrary_decorators(self) -> bool {
        self.minor() >= 9
    }

    /// bpo-37444: starred expressions in `for x in *a, b:` (3.9+).
    #[inline]
    pub const fn supports_unpacking_in_for(self) -> bool {
        self.minor() >= 9
    }

    /// 3.9+: starred expressions on RHS of augmented assignment `x += *a, b`.
    #[inline]
    pub const fn supports_unpacking_in_augassign(self) -> bool {
        self.minor() >= 9
    }

    /// Parenthesized multi-item `with (a, b):` (3.9 PEG + `CHECK_VERSION(9)`, documented in 3.10).
    #[inline]
    pub const fn supports_parenthesized_with(self) -> bool {
        self.minor() >= 9
    }

    /// PEP 634: structural pattern matching `match` / `case` (3.10+).
    #[inline]
    pub const fn supports_match_stmt(self) -> bool {
        self.minor() >= 10
    }

    /// bpo-40693: walrus `:=` in subscripts `a[x := 1]`, set literals `{x := 1}`, and set comprehensions (3.10+).
    #[inline]
    pub const fn supports_walrus_in_subscripts_and_sets(self) -> bool {
        self.minor() >= 10
    }

    /// PEP 654: exception groups `except*` (3.11+).
    #[inline]
    pub const fn supports_except_star(self) -> bool {
        self.minor() >= 11
    }

    /// PEP 646: starred expressions in subscripts `a[*b]` (3.11+).
    #[inline]
    pub const fn supports_starred_slices(self) -> bool {
        self.minor() >= 11
    }

    /// PEP 646: starred annotation on `*args: *Ts` (3.11+).
    #[inline]
    pub const fn supports_starred_vararg_annotation(self) -> bool {
        self.minor() >= 11
    }

    /// PEP 701: generalized f-strings (quote reuse, backslashes, comments, newlines, space after `!conv`, nesting 3) (3.12+).
    #[inline]
    pub const fn supports_pep701_fstrings(self) -> bool {
        self.minor() >= 12
    }

    /// PEP 695: type parameter syntax (`type`, `[T, *Ts, **P]`) (3.12+).
    #[inline]
    pub const fn supports_pep695_type_params(self) -> bool {
        self.minor() >= 12
    }

    /// PEP 696: type parameter defaults `[T = int]` (3.13+).
    #[inline]
    pub const fn supports_pep696_type_param_defaults(self) -> bool {
        self.minor() >= 13
    }

    /// 3.13+: `TYPE_COMMENT` allowed on parenthesized synchronous `with (...)`.
    #[inline]
    pub const fn supports_type_comment_on_paren_with(self) -> bool {
        self.minor() >= 13
    }

    /// PEP 750: template string literals `t"..."` (3.14+).
    #[inline]
    pub const fn supports_t_strings(self) -> bool {
        self.minor() >= 14
    }

    /// PEP 758: unparenthesized `except A, B:` and `except* A, B:` (3.14+).
    #[inline]
    pub const fn supports_unparenthesized_except(self) -> bool {
        self.minor() >= 14
    }

    /// 3.14+: unknown `from __future__ import` checked during parsing rather than compilation.
    #[inline]
    pub const fn checks_future_import_at_parse_time(self) -> bool {
        self.minor() >= 14
    }

    /// PEP 765: `SyntaxWarning` on `return` / `break` / `continue` exiting `finally` (3.14+).
    #[inline]
    pub const fn warns_control_flow_exiting_finally(self) -> bool {
        self.minor() >= 14
    }

    /// Maximum format-spec expression nesting depth inside a single f-string/t-string (`2` in 3.6–3.11, `3` in 3.12–3.14).
    #[inline]
    pub const fn max_fstring_expr_nesting(self) -> u8 {
        if self.minor() >= 12 { 3 } else { 2 }
    }
}

impl fmt::Display for PythonVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "3.{}", self.minor())
    }
}

impl FromStr for PythonVersion {
    type Err = ParsePythonVersionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        let trimmed = trimmed
            .strip_prefix("py")
            .or_else(|| trimmed.strip_prefix("PY"))
            .unwrap_or(trimmed);

        if let Some((maj_str, min_str)) = trimmed.split_once('.') {
            if let (Ok(maj), Ok(min)) = (maj_str.parse::<u8>(), min_str.parse::<u8>())
                && let Some(v) = Self::from_tuple(maj, min)
            {
                return Ok(v);
            }
        } else if let Some(rest) = trimmed.strip_prefix('3')
            && let Ok(min) = rest.parse::<u8>()
            && let Some(v) = Self::from_tuple(3, min)
        {
            return Ok(v);
        }

        Err(ParsePythonVersionError {
            input: s.to_owned(),
        })
    }
}
