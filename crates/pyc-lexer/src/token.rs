//! Compact 12-byte token representation and version/string metadata flags.

use pyc_source::TextRange;

/// 1-byte token discriminant covering Python 3.0 through 3.14.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(u8)]
pub enum TokenKind {
    // Structural tokens
    Newline,
    Indent,
    Dedent,
    Eof,
    TypeComment,
    TypeIgnore,

    // Identifiers (soft keywords match on raw source slice before NFKC normalization)
    Name,

    // Hard keywords (35 total in Python 3.7+; Async/Await gated by AsyncKeywordMode)
    False,
    None,
    True,
    And,
    As,
    Assert,
    Async,
    Await,
    Break,
    Class,
    Continue,
    Def,
    Del,
    Elif,
    Else,
    Except,
    Finally,
    For,
    From,
    Global,
    If,
    Import,
    In,
    Is,
    Lambda,
    Nonlocal,
    Not,
    Or,
    Pass,
    Raise,
    Return,
    Try,
    While,
    With,
    Yield,

    // Literals
    Int,
    Float,
    Complex,
    String,
    Bytes,

    // PEP 701 f-string and PEP 750 t-string tokens
    FStringStart,
    FStringMiddle,
    FStringEnd,
    TStringStart,
    TStringMiddle,
    TStringEnd,

    // Delimiters
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Colon,
    Comma,
    Semi,
    Dot,
    Ellipsis,
    Arrow,
    Exclamation,

    // Assignment & Operators
    ColonEqual,
    Equal,
    Plus,
    Minus,
    Star,
    DoubleStar,
    Slash,
    DoubleSlash,
    Percent,
    At,
    LShift,
    RShift,
    BitAnd,
    BitOr,
    BitXor,
    Tilde,

    // Comparisons
    EqEqual,
    NotEqual,
    /// `<>` (valid iff `from __future__ import barry_as_FLUFL` on Python 3.1+).
    LtGt,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,

    // Augmented assignments
    PlusEqual,
    MinusEqual,
    StarEqual,
    DoubleStarEqual,
    SlashEqual,
    DoubleSlashEqual,
    PercentEqual,
    AtEqual,
    BitAndEqual,
    BitOrEqual,
    BitXorEqual,
    LShiftEqual,
    RShiftEqual,

    // Unrecognized / error token
    Unknown,
}

impl TokenKind {
    /// Returns `true` for tokens that act as statement/expression separators or EOF.
    #[inline]
    pub const fn is_eof(self) -> bool {
        matches!(self, Self::Eof)
    }

    /// Returns `true` if this token is an augmented assignment operator (`+=`, ..., `@=`).
    #[inline]
    pub const fn is_augassign(self) -> bool {
        matches!(
            self,
            Self::PlusEqual
                | Self::MinusEqual
                | Self::StarEqual
                | Self::DoubleStarEqual
                | Self::SlashEqual
                | Self::DoubleSlashEqual
                | Self::PercentEqual
                | Self::AtEqual
                | Self::BitAndEqual
                | Self::BitOrEqual
                | Self::BitXorEqual
                | Self::LShiftEqual
                | Self::RShiftEqual
        )
    }

    /// Looks up a hard Python keyword on a raw ASCII slice.
    #[inline]
    pub fn keyword_from_str(raw: &str) -> Option<Self> {
        match raw {
            "False" => Some(Self::False),
            "None" => Some(Self::None),
            "True" => Some(Self::True),
            "and" => Some(Self::And),
            "as" => Some(Self::As),
            "assert" => Some(Self::Assert),
            "async" => Some(Self::Async),
            "await" => Some(Self::Await),
            "break" => Some(Self::Break),
            "class" => Some(Self::Class),
            "continue" => Some(Self::Continue),
            "def" => Some(Self::Def),
            "del" => Some(Self::Del),
            "elif" => Some(Self::Elif),
            "else" => Some(Self::Else),
            "except" => Some(Self::Except),
            "finally" => Some(Self::Finally),
            "for" => Some(Self::For),
            "from" => Some(Self::From),
            "global" => Some(Self::Global),
            "if" => Some(Self::If),
            "import" => Some(Self::Import),
            "in" => Some(Self::In),
            "is" => Some(Self::Is),
            "lambda" => Some(Self::Lambda),
            "nonlocal" => Some(Self::Nonlocal),
            "not" => Some(Self::Not),
            "or" => Some(Self::Or),
            "pass" => Some(Self::Pass),
            "raise" => Some(Self::Raise),
            "return" => Some(Self::Return),
            "try" => Some(Self::Try),
            "while" => Some(Self::While),
            "with" => Some(Self::With),
            "yield" => Some(Self::Yield),
            _ => None,
        }
    }
}

/// 16-bit metadata flags packed into every [`Token`].
#[derive(Copy, Clone, Eq, PartialEq, Hash, Default, Debug)]
pub struct TokenFlags(u16);

impl TokenFlags {
    pub const EMPTY: Self = Self(0);
    /// String/bytes/f-string/t-string has `r` / `R` prefix.
    pub const RAW: Self = Self(1 << 0);
    /// String has `u` / `U` prefix (`Constant.kind = 'u'`).
    pub const UNICODE: Self = Self(1 << 1);
    /// Bytes literal (`b` / `B`).
    pub const BYTES: Self = Self(1 << 2);
    /// Triple-quoted string (`'''` or `"""`).
    pub const TRIPLE: Self = Self(1 << 3);
    /// Double-quoted string (`"` or `"""`); otherwise single-quoted.
    pub const DOUBLE_QUOTE: Self = Self(1 << 4);
    /// Bytes literal used `rb` prefix order (requires Python 3.3+).
    pub const RAW_BEFORE_BYTES: Self = Self(1 << 5);
    /// `FStringMiddle`/`TStringMiddle` was scanned inside a format specification (no `{{`/`}}` unescaping).
    pub const IN_FORMAT_SPEC: Self = Self(1 << 6);
    /// PEP 701: f-string reused outer quote delimiter inside `{...}` (3.12+).
    pub const FSTRING_QUOTE_REUSE: Self = Self(1 << 7);
    /// PEP 701: backslash appeared inside `{...}` expression (3.12+).
    pub const FSTRING_BACKSLASH_IN_EXPR: Self = Self(1 << 8);
    /// PEP 701: `#` comment appeared inside `{...}` expression (3.12+).
    pub const FSTRING_COMMENT_IN_EXPR: Self = Self(1 << 9);
    /// PEP 701: newline appeared inside single-quoted f-string `{...}` (3.12+).
    pub const FSTRING_NEWLINE_IN_SINGLE: Self = Self(1 << 10);
    /// PEP 701: whitespace appeared between `!conv` and `:`/`}` (3.12+).
    pub const FSTRING_SPACE_AFTER_CONV: Self = Self(1 << 11);
    /// Numeric literal contains PEP 515 underscores (3.6+).
    pub const NUMBER_UNDERSCORE: Self = Self(1 << 12);
    /// Identifier contains non-ASCII UTF-8 bytes (needs NFKC normalization).
    pub const NON_ASCII_IDENT: Self = Self(1 << 13);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub const fn quote_byte(self) -> u8 {
        if self.contains(Self::DOUBLE_QUOTE) {
            b'"'
        } else {
            b'\''
        }
    }

    #[inline]
    pub const fn quote_len(self) -> usize {
        if self.contains(Self::TRIPLE) { 3 } else { 1 }
    }
}

/// Compact 12-byte token produced by the lexer.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct Token {
    pub kind: TokenKind,
    pub flags: TokenFlags,
    pub range: TextRange,
}

impl Token {
    /// Creates a new token with empty flags.
    #[inline]
    pub const fn new(kind: TokenKind, range: TextRange) -> Self {
        Self {
            kind,
            flags: TokenFlags::EMPTY,
            range,
        }
    }

    /// Creates a new token with explicit flags.
    #[inline]
    pub const fn with_flags(kind: TokenKind, flags: TokenFlags, range: TextRange) -> Self {
        Self { kind, flags, range }
    }
}

const _: () = assert!(std::mem::size_of::<TokenKind>() == 1);
const _: () = assert!(std::mem::size_of::<TokenFlags>() == 2);
const _: () = assert!(std::mem::size_of::<Token>() == 12);
