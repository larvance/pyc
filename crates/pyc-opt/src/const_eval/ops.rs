//! Pure Python 3.14 constant evaluation and final built-in type-tag semantics (`--fconst-eval`,
//! `--static-errors`).
//!
//! Zero-false-positive invariant: `EvalOutcome::AlwaysRaises` is ONLY returned when EVERY
//! operand has a mathematically proven final built-in type (`PyTypeTag`), never for `Unknown`
//! values or user-defined classes that may implement custom dunders (`__add__`, `__radd__`, etc.).

use std::fmt::Write as _;

use pyc_ir::{BinOpKind, CmpKind, FuncId, MathUnaryOp, UnaryOpKind, ValueId};

/// Inline 48-bit signed integer range representable inside NaN-boxed `PyVal` without `BigInt`.
pub const INLINE_INT_MIN: i64 = -(1i64 << 47);
pub const INLINE_INT_MAX: i64 = (1i64 << 47) - 1;

/// Maximum constant string length produced by compile-time `str * int` or concatenation.
pub const MAX_CONST_STR_BYTES: usize = 4096;

/// Proven exact built-in Python type tag (never a user subclass with custom dunders).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum PyTypeTag {
    Int,
    Float,
    Bool,
    Str,
    Bytes,
    NoneType,
    List,
    Tuple,
    Dict,
    Set,
    Func(FuncId),
    Slice,
}

impl PyTypeTag {
    /// Returns the exact CPython `__name__` for this built-in type.
    #[inline]
    pub const fn py_name(self) -> &'static str {
        match self {
            Self::Int => "int",
            Self::Float => "float",
            Self::Bool => "bool",
            Self::Str => "str",
            Self::Bytes => "bytes",
            Self::NoneType => "NoneType",
            Self::List => "list",
            Self::Tuple => "tuple",
            Self::Dict => "dict",
            Self::Set => "set",
            Self::Func(_) => "function",
            Self::Slice => "slice",
        }
    }

    #[inline]
    pub const fn is_int_or_bool(self) -> bool {
        matches!(self, Self::Int | Self::Bool)
    }

    #[inline]
    pub const fn is_numeric(self) -> bool {
        matches!(self, Self::Int | Self::Bool | Self::Float)
    }

    #[inline]
    pub const fn is_callable(self) -> bool {
        matches!(self, Self::Func(_))
    }

    #[inline]
    pub const fn is_subscriptable(self) -> bool {
        matches!(
            self,
            Self::Str | Self::Bytes | Self::List | Self::Tuple | Self::Dict
        )
    }

    #[inline]
    pub const fn is_iterable(self) -> bool {
        matches!(
            self,
            Self::Str | Self::Bytes | Self::List | Self::Tuple | Self::Dict | Self::Set
        )
    }

    #[inline]
    pub const fn is_sized(self) -> bool {
        matches!(
            self,
            Self::Str | Self::Bytes | Self::List | Self::Tuple | Self::Dict | Self::Set
        )
    }
}

/// Hashable constant dictionary key for compile-time literal dict analysis.
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub enum ConstKey {
    Int(i64),
    Str(String),
    None,
}

/// Concrete scalar/string constant produced by constant folding.
#[derive(Clone, PartialEq, Debug)]
pub enum ConstScalar {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Bytes(Vec<u8>),
    NoneVal,
}

/// Abstract value lattice element tracked per SSA [`ValueId`].
#[derive(Clone, PartialEq, Debug, Default)]
pub enum AbstractVal {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Bytes(Vec<u8>),
    NoneVal,
    Slice(Option<i64>, Option<i64>, Option<i64>),
    LiteralTuple(Vec<ValueId>),
    LiteralList {
        elems: Vec<ValueId>,
        mutated: bool,
    },
    LiteralDict {
        entries: Vec<(ConstKey, ValueId)>,
        all_keys_const: bool,
        mutated: bool,
    },
    /// Proven exact final built-in type tag, value unknown at compile time.
    FinalType(PyTypeTag),
    /// Dynamic / user-class / unknown value (never flagged as a static error).
    #[default]
    Unknown,
}

impl AbstractVal {
    /// Returns the proven final [`PyTypeTag`] of this abstract value, or `None` if `Unknown`.
    #[inline]
    pub const fn type_tag(&self) -> Option<PyTypeTag> {
        match self {
            Self::Int(_) => Some(PyTypeTag::Int),
            Self::Float(_) => Some(PyTypeTag::Float),
            Self::Bool(_) => Some(PyTypeTag::Bool),
            Self::Str(_) => Some(PyTypeTag::Str),
            Self::Bytes(_) => Some(PyTypeTag::Bytes),
            Self::NoneVal => Some(PyTypeTag::NoneType),
            Self::Slice(_, _, _) => Some(PyTypeTag::Slice),
            Self::LiteralTuple(_) => Some(PyTypeTag::Tuple),
            Self::LiteralList { .. } => Some(PyTypeTag::List),
            Self::LiteralDict { .. } => Some(PyTypeTag::Dict),
            Self::FinalType(t) => Some(*t),
            Self::Unknown => None,
        }
    }

    /// Extracts an integer value (`bool` coerces to `0`/`1`, matching Python's `bool <: int`).
    #[inline]
    pub const fn as_int_or_bool(&self) -> Option<i64> {
        match self {
            Self::Int(k) => Some(*k),
            Self::Bool(b) => Some(if *b { 1 } else { 0 }),
            _ => None,
        }
    }

    /// Extracts a numeric value coerced to `f64` when constant.
    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(k) => Some(*k as f64),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    /// Extracts a constant hashable key (Python hashes `True == 1`, `False == 0`).
    pub fn as_const_key(&self) -> Option<ConstKey> {
        match self {
            Self::Int(k) => Some(ConstKey::Int(*k)),
            Self::Bool(b) => Some(ConstKey::Int(if *b { 1 } else { 0 })),
            Self::Str(s) => Some(ConstKey::Str(s.clone())),
            Self::NoneVal => Some(ConstKey::None),
            _ => None,
        }
    }
}

/// Result of abstractly evaluating a Python operation.
#[derive(Clone, PartialEq, Debug)]
pub enum EvalOutcome {
    Const(ConstScalar),
    AlwaysRaises {
        code: u16,
        exc_type: &'static str,
        msg: String,
    },
    Unknown,
}

#[inline]
pub const fn fits_inline_int(v: i128) -> Option<i64> {
    if v >= (INLINE_INT_MIN as i128) && v <= (INLINE_INT_MAX as i128) {
        Some(v as i64)
    } else {
        None
    }
}

/// Exact Python integer floor division and modulo (`divmod(a, b)` for `b != 0`).
pub const fn py_int_divmod(a: i64, b: i64) -> Option<(i64, i64)> {
    if b == 0 {
        return None;
    }
    let a128 = a as i128;
    let b128 = b as i128;
    let mut q = a128 / b128;
    let mut r = a128 % b128;
    if r != 0 && (r < 0) != (b128 < 0) {
        q -= 1;
        r += b128;
    }
    let Some(q64) = fits_inline_int(q) else {
        return None;
    };
    let Some(r64) = fits_inline_int(r) else {
        return None;
    };
    Some((q64, r64))
}

const fn binop_symbol(kind: BinOpKind) -> &'static str {
    match kind {
        BinOpKind::Add => "+",
        BinOpKind::Sub => "-",
        BinOpKind::Mul => "*",
        BinOpKind::Div => "/",
        BinOpKind::FloorDiv => "//",
        BinOpKind::Mod => "%",
        BinOpKind::Pow => "**",
        BinOpKind::MatMult => "@",
        BinOpKind::BitAnd => "&",
        BinOpKind::BitOr => "|",
        BinOpKind::BitXor => "^",
        BinOpKind::LShift => "<<",
        BinOpKind::RShift => ">>",
    }
}

/// Evaluates `lhs <kind> rhs` under exact Python 3.14 built-in semantics.
pub fn eval_binop(kind: BinOpKind, lhs: &AbstractVal, rhs: &AbstractVal) -> EvalOutcome {
    let (Some(lt), Some(rt)) = (lhs.type_tag(), rhs.type_tag()) else {
        return EvalOutcome::Unknown;
    };

    // 1. Validate built-in type compatibility first (exact zero-false-positive check).
    let valid_types = match kind {
        BinOpKind::Add => {
            (lt.is_numeric() && rt.is_numeric())
                || (lt == PyTypeTag::Str && rt == PyTypeTag::Str)
                || (lt == PyTypeTag::Bytes && rt == PyTypeTag::Bytes)
                || (lt == PyTypeTag::List && rt == PyTypeTag::List)
                || (lt == PyTypeTag::Tuple && rt == PyTypeTag::Tuple)
        }
        BinOpKind::Sub => {
            (lt.is_numeric() && rt.is_numeric()) || (lt == PyTypeTag::Set && rt == PyTypeTag::Set)
        }
        BinOpKind::Mul => {
            (lt.is_numeric() && rt.is_numeric())
                || (matches!(
                    lt,
                    PyTypeTag::Str | PyTypeTag::Bytes | PyTypeTag::List | PyTypeTag::Tuple
                ) && rt.is_int_or_bool())
                || (lt.is_int_or_bool()
                    && matches!(
                        rt,
                        PyTypeTag::Str | PyTypeTag::Bytes | PyTypeTag::List | PyTypeTag::Tuple
                    ))
        }
        BinOpKind::Div | BinOpKind::FloorDiv | BinOpKind::Pow => lt.is_numeric() && rt.is_numeric(),
        BinOpKind::Mod => {
            (lt.is_numeric() && rt.is_numeric()) || lt == PyTypeTag::Str || lt == PyTypeTag::Bytes
        }
        BinOpKind::MatMult => false,
        BinOpKind::BitAnd | BinOpKind::BitXor => {
            (lt.is_int_or_bool() && rt.is_int_or_bool())
                || (lt == PyTypeTag::Set && rt == PyTypeTag::Set)
        }
        BinOpKind::BitOr => {
            (lt.is_int_or_bool() && rt.is_int_or_bool())
                || (lt == PyTypeTag::Set && rt == PyTypeTag::Set)
                || (lt == PyTypeTag::Dict && rt == PyTypeTag::Dict)
        }
        BinOpKind::LShift | BinOpKind::RShift => lt.is_int_or_bool() && rt.is_int_or_bool(),
    };

    if !valid_types {
        let msg = if kind == BinOpKind::Add {
            match lt {
                PyTypeTag::Str => {
                    format!("can only concatenate str (not \"{}\") to str", rt.py_name())
                }
                PyTypeTag::Bytes => format!("can't concat {} to bytes", rt.py_name()),
                PyTypeTag::List => format!(
                    "can only concatenate list (not \"{}\") to list",
                    rt.py_name()
                ),
                PyTypeTag::Tuple => format!(
                    "can only concatenate tuple (not \"{}\") to tuple",
                    rt.py_name()
                ),
                _ => format!(
                    "unsupported operand type(s) for +: '{}' and '{}'",
                    lt.py_name(),
                    rt.py_name()
                ),
            }
        } else {
            format!(
                "unsupported operand type(s) for {}: '{}' and '{}'",
                binop_symbol(kind),
                lt.py_name(),
                rt.py_name()
            )
        };
        return EvalOutcome::AlwaysRaises {
            code: 4001,
            exc_type: "TypeError",
            msg,
        };
    }

    // 2. Guaranteed ZeroDivisionError even when LHS is only known by type tag (e.g. `x / 0`).
    if lt.is_numeric() && rt.is_numeric() {
        let rhs_is_zero = match rhs {
            AbstractVal::Int(0) | AbstractVal::Bool(false) => true,
            AbstractVal::Float(f) if *f == 0.0 => true,
            _ => false,
        };
        if rhs_is_zero {
            let is_float_op = lt == PyTypeTag::Float || rt == PyTypeTag::Float;
            match kind {
                BinOpKind::Div => {
                    return EvalOutcome::AlwaysRaises {
                        code: 4004,
                        exc_type: "ZeroDivisionError",
                        msg: if is_float_op {
                            "float division by zero".to_owned()
                        } else {
                            "division by zero".to_owned()
                        },
                    };
                }
                BinOpKind::FloorDiv => {
                    return EvalOutcome::AlwaysRaises {
                        code: 4004,
                        exc_type: "ZeroDivisionError",
                        msg: if is_float_op {
                            "float floor division by zero".to_owned()
                        } else {
                            "integer division or modulo by zero".to_owned()
                        },
                    };
                }
                BinOpKind::Mod => {
                    return EvalOutcome::AlwaysRaises {
                        code: 4004,
                        exc_type: "ZeroDivisionError",
                        msg: if is_float_op {
                            "float modulo".to_owned()
                        } else {
                            "integer division or modulo by zero".to_owned()
                        },
                    };
                }
                _ => {}
            }
        }
    }

    // 3. String concatenation & repetition folding.
    if kind == BinOpKind::Add
        && let (AbstractVal::Str(a), AbstractVal::Str(b)) = (lhs, rhs)
    {
        if a.len().saturating_add(b.len()) <= MAX_CONST_STR_BYTES {
            let mut out = String::with_capacity(a.len() + b.len());
            out.push_str(a);
            out.push_str(b);
            return EvalOutcome::Const(ConstScalar::Str(out));
        }
        return EvalOutcome::Unknown;
    }
    if kind == BinOpKind::Mul {
        let str_rep = match (lhs, rhs) {
            (AbstractVal::Str(s), n) => n.as_int_or_bool().map(|k| (s.as_str(), k)),
            (n, AbstractVal::Str(s)) => n.as_int_or_bool().map(|k| (s.as_str(), k)),
            _ => None,
        };
        if let Some((s, count)) = str_rep {
            if count <= 0 || s.is_empty() {
                return EvalOutcome::Const(ConstScalar::Str(String::new()));
            }
            if let Ok(n) = usize::try_from(count)
                && s.len().saturating_mul(n) <= MAX_CONST_STR_BYTES
            {
                return EvalOutcome::Const(ConstScalar::Str(s.repeat(n)));
            }
            return EvalOutcome::Unknown;
        }
    }

    // 4. Integer arithmetic folding (fits inline 48-bit int).
    if lt.is_int_or_bool()
        && rt.is_int_or_bool()
        && let (Some(a), Some(b)) = (lhs.as_int_or_bool(), rhs.as_int_or_bool())
    {
        return eval_const_int_binop(kind, a, b);
    }

    // 5. Float / mixed int+float arithmetic folding.
    if lt.is_numeric()
        && rt.is_numeric()
        && (lt == PyTypeTag::Float || rt == PyTypeTag::Float)
        && let (Some(a), Some(b)) = (lhs.as_f64(), rhs.as_f64())
    {
        return eval_const_float_binop(kind, a, b);
    }

    EvalOutcome::Unknown
}

fn eval_const_int_binop(kind: BinOpKind, a: i64, b: i64) -> EvalOutcome {
    let a128 = a as i128;
    let b128 = b as i128;
    match kind {
        BinOpKind::Add => fits_inline_int(a128 + b128).map_or(EvalOutcome::Unknown, |v| {
            EvalOutcome::Const(ConstScalar::Int(v))
        }),
        BinOpKind::Sub => fits_inline_int(a128 - b128).map_or(EvalOutcome::Unknown, |v| {
            EvalOutcome::Const(ConstScalar::Int(v))
        }),
        BinOpKind::Mul => fits_inline_int(a128 * b128).map_or(EvalOutcome::Unknown, |v| {
            EvalOutcome::Const(ConstScalar::Int(v))
        }),
        BinOpKind::Div => {
            let res = (a as f64) / (b as f64);
            if res.is_finite() {
                EvalOutcome::Const(ConstScalar::Float(res))
            } else {
                EvalOutcome::Unknown
            }
        }
        BinOpKind::FloorDiv => py_int_divmod(a, b).map_or(EvalOutcome::Unknown, |(q, _)| {
            EvalOutcome::Const(ConstScalar::Int(q))
        }),
        BinOpKind::Mod => py_int_divmod(a, b).map_or(EvalOutcome::Unknown, |(_, r)| {
            EvalOutcome::Const(ConstScalar::Int(r))
        }),
        BinOpKind::Pow => {
            if b < 0 {
                if a == 0 {
                    return EvalOutcome::AlwaysRaises {
                        code: 4004,
                        exc_type: "ZeroDivisionError",
                        msg: "0.0 cannot be raised to a negative power".to_owned(),
                    };
                }
                let res = (a as f64).powf(b as f64);
                return if res.is_finite() {
                    EvalOutcome::Const(ConstScalar::Float(res))
                } else {
                    EvalOutcome::Unknown
                };
            }
            if b > 60 {
                return EvalOutcome::Unknown;
            }
            let mut acc: i128 = 1;
            let mut base: i128 = a128;
            let mut exp = b as u32;
            while exp > 0 {
                if (exp & 1) != 0 {
                    let Some(next) = acc.checked_mul(base) else {
                        return EvalOutcome::Unknown;
                    };
                    if fits_inline_int(next).is_none() {
                        return EvalOutcome::Unknown;
                    }
                    acc = next;
                }
                exp >>= 1;
                if exp > 0 {
                    let Some(next_b) = base.checked_mul(base) else {
                        return EvalOutcome::Unknown;
                    };
                    if fits_inline_int(next_b).is_none() {
                        return EvalOutcome::Unknown;
                    }
                    base = next_b;
                }
            }
            fits_inline_int(acc).map_or(EvalOutcome::Unknown, |v| {
                EvalOutcome::Const(ConstScalar::Int(v))
            })
        }
        BinOpKind::BitAnd => EvalOutcome::Const(ConstScalar::Int(a & b)),
        BinOpKind::BitOr => EvalOutcome::Const(ConstScalar::Int(a | b)),
        BinOpKind::BitXor => EvalOutcome::Const(ConstScalar::Int(a ^ b)),
        BinOpKind::LShift => {
            if !(0..=46).contains(&b) {
                return EvalOutcome::Unknown;
            }
            let shifted = a128 << (b as u32);
            fits_inline_int(shifted).map_or(EvalOutcome::Unknown, |v| {
                EvalOutcome::Const(ConstScalar::Int(v))
            })
        }
        BinOpKind::RShift => {
            if b < 0 {
                return EvalOutcome::Unknown;
            }
            let res = if b >= 63 {
                if a < 0 { -1 } else { 0 }
            } else {
                a >> (b as u32)
            };
            EvalOutcome::Const(ConstScalar::Int(res))
        }
        BinOpKind::MatMult => EvalOutcome::Unknown,
    }
}

fn eval_const_float_binop(kind: BinOpKind, a: f64, b: f64) -> EvalOutcome {
    if !a.is_finite() || !b.is_finite() {
        return EvalOutcome::Unknown;
    }
    let res = match kind {
        BinOpKind::Add => a + b,
        BinOpKind::Sub => a - b,
        BinOpKind::Mul => a * b,
        BinOpKind::Div => a / b,
        BinOpKind::FloorDiv => (a / b).floor(),
        BinOpKind::Mod => {
            let mut r = a % b;
            if r != 0.0 && (r < 0.0) != (b < 0.0) {
                r += b;
            }
            r
        }
        BinOpKind::Pow => {
            if a == 0.0 && b < 0.0 {
                return EvalOutcome::AlwaysRaises {
                    code: 4004,
                    exc_type: "ZeroDivisionError",
                    msg: "0.0 cannot be raised to a negative power".to_owned(),
                };
            }
            if a < 0.0 && b.fract() != 0.0 {
                // Python returns `complex` for negative base with fractional exponent!
                return EvalOutcome::Unknown;
            }
            a.powf(b)
        }
        _ => return EvalOutcome::Unknown,
    };
    if res.is_finite() {
        EvalOutcome::Const(ConstScalar::Float(res))
    } else {
        EvalOutcome::Unknown
    }
}

/// Evaluates unary `<kind> arg` under exact Python 3.14 built-in semantics.
pub fn eval_unaryop(kind: UnaryOpKind, arg: &AbstractVal) -> EvalOutcome {
    if kind == UnaryOpKind::Not {
        return match eval_truthy(arg) {
            Some(b) => EvalOutcome::Const(ConstScalar::Bool(!b)),
            None => EvalOutcome::Unknown,
        };
    }
    let Some(t) = arg.type_tag() else {
        return EvalOutcome::Unknown;
    };
    match kind {
        UnaryOpKind::Pos => {
            if !t.is_numeric() {
                return EvalOutcome::AlwaysRaises {
                    code: 4001,
                    exc_type: "TypeError",
                    msg: format!("bad operand type for unary +: '{}'", t.py_name()),
                };
            }
            match arg {
                AbstractVal::Int(k) => EvalOutcome::Const(ConstScalar::Int(*k)),
                AbstractVal::Bool(b) => {
                    EvalOutcome::Const(ConstScalar::Int(if *b { 1 } else { 0 }))
                }
                AbstractVal::Float(f) => EvalOutcome::Const(ConstScalar::Float(*f)),
                _ => EvalOutcome::Unknown,
            }
        }
        UnaryOpKind::Neg => {
            if !t.is_numeric() {
                return EvalOutcome::AlwaysRaises {
                    code: 4001,
                    exc_type: "TypeError",
                    msg: format!("bad operand type for unary -: '{}'", t.py_name()),
                };
            }
            match arg {
                AbstractVal::Int(k) => fits_inline_int(-(*k as i128))
                    .map_or(EvalOutcome::Unknown, |v| {
                        EvalOutcome::Const(ConstScalar::Int(v))
                    }),
                AbstractVal::Bool(b) => {
                    EvalOutcome::Const(ConstScalar::Int(if *b { -1 } else { 0 }))
                }
                AbstractVal::Float(f) => EvalOutcome::Const(ConstScalar::Float(-*f)),
                _ => EvalOutcome::Unknown,
            }
        }
        UnaryOpKind::Invert => {
            if !t.is_int_or_bool() {
                return EvalOutcome::AlwaysRaises {
                    code: 4001,
                    exc_type: "TypeError",
                    msg: format!("bad operand type for unary ~: '{}'", t.py_name()),
                };
            }
            match arg.as_int_or_bool() {
                Some(k) => fits_inline_int(!k as i128).map_or(EvalOutcome::Unknown, |v| {
                    EvalOutcome::Const(ConstScalar::Int(v))
                }),
                None => EvalOutcome::Unknown,
            }
        }
        UnaryOpKind::Not => EvalOutcome::Unknown,
    }
}

/// Evaluates `lhs <kind> rhs` comparison under exact Python 3.14 built-in semantics.
pub fn eval_cmp(kind: CmpKind, lhs: &AbstractVal, rhs: &AbstractVal) -> EvalOutcome {
    let (Some(lt), Some(rt)) = (lhs.type_tag(), rhs.type_tag()) else {
        // Still allow `x is None` -> `false` when one side is provably non-None final type!
        if matches!(kind, CmpKind::Is | CmpKind::IsNot) {
            let one_none_other_not = matches!(
                (lhs.type_tag(), rhs.type_tag()),
                (Some(PyTypeTag::NoneType), Some(t)) | (Some(t), Some(PyTypeTag::NoneType))
                    if t != PyTypeTag::NoneType
            );
            if one_none_other_not {
                return EvalOutcome::Const(ConstScalar::Bool(kind == CmpKind::IsNot));
            }
        }
        return EvalOutcome::Unknown;
    };

    match kind {
        CmpKind::Is | CmpKind::IsNot => {
            let is_eq = if lt == PyTypeTag::NoneType && rt == PyTypeTag::NoneType {
                Some(true)
            } else if lt == PyTypeTag::Bool && rt == PyTypeTag::Bool {
                match (lhs, rhs) {
                    (AbstractVal::Bool(a), AbstractVal::Bool(b)) => Some(a == b),
                    _ => None,
                }
            } else if lt != rt {
                Some(false)
            } else {
                None
            };
            is_eq.map_or(EvalOutcome::Unknown, |eq| {
                EvalOutcome::Const(ConstScalar::Bool(if kind == CmpKind::Is {
                    eq
                } else {
                    !eq
                }))
            })
        }
        CmpKind::Eq | CmpKind::NotEq => {
            let eq = if lt.is_numeric() && rt.is_numeric() {
                if lt.is_int_or_bool() && rt.is_int_or_bool() {
                    match (lhs.as_int_or_bool(), rhs.as_int_or_bool()) {
                        (Some(a), Some(b)) => Some(a == b),
                        _ => None,
                    }
                } else {
                    match (lhs.as_f64(), rhs.as_f64()) {
                        (Some(a), Some(b)) if a.is_finite() && b.is_finite() => Some(a == b),
                        _ => None,
                    }
                }
            } else if lt != rt {
                // Distinct non-numeric final built-in types are never equal in Python.
                Some(false)
            } else {
                match (lhs, rhs) {
                    (AbstractVal::NoneVal, AbstractVal::NoneVal) => Some(true),
                    (AbstractVal::Str(a), AbstractVal::Str(b)) => Some(a == b),
                    (AbstractVal::Bytes(a), AbstractVal::Bytes(b)) => Some(a == b),
                    _ => None,
                }
            };
            eq.map_or(EvalOutcome::Unknown, |e| {
                EvalOutcome::Const(ConstScalar::Bool(if kind == CmpKind::Eq { e } else { !e }))
            })
        }
        CmpKind::Lt | CmpKind::LtE | CmpKind::Gt | CmpKind::GtE => {
            let valid = (lt.is_numeric() && rt.is_numeric())
                || (lt == rt
                    && matches!(
                        lt,
                        PyTypeTag::Str
                            | PyTypeTag::Bytes
                            | PyTypeTag::List
                            | PyTypeTag::Tuple
                            | PyTypeTag::Set
                    ));
            if !valid {
                let sym = match kind {
                    CmpKind::Lt => "<",
                    CmpKind::LtE => "<=",
                    CmpKind::Gt => ">",
                    CmpKind::GtE => ">=",
                    _ => "<",
                };
                return EvalOutcome::AlwaysRaises {
                    code: 4001,
                    exc_type: "TypeError",
                    msg: format!(
                        "'{sym}' not supported between instances of '{}' and '{}'",
                        lt.py_name(),
                        rt.py_name()
                    ),
                };
            }
            if lt.is_int_or_bool()
                && rt.is_int_or_bool()
                && let (Some(a), Some(b)) = (lhs.as_int_or_bool(), rhs.as_int_or_bool())
            {
                let res = match kind {
                    CmpKind::Lt => a < b,
                    CmpKind::LtE => a <= b,
                    CmpKind::Gt => a > b,
                    CmpKind::GtE => a >= b,
                    _ => false,
                };
                return EvalOutcome::Const(ConstScalar::Bool(res));
            }
            if lt.is_numeric()
                && rt.is_numeric()
                && let (Some(a), Some(b)) = (lhs.as_f64(), rhs.as_f64())
                && a.is_finite()
                && b.is_finite()
            {
                let res = match kind {
                    CmpKind::Lt => a < b,
                    CmpKind::LtE => a <= b,
                    CmpKind::Gt => a > b,
                    CmpKind::GtE => a >= b,
                    _ => false,
                };
                return EvalOutcome::Const(ConstScalar::Bool(res));
            }
            if let (AbstractVal::Str(a), AbstractVal::Str(b)) = (lhs, rhs) {
                let res = match kind {
                    CmpKind::Lt => a < b,
                    CmpKind::LtE => a <= b,
                    CmpKind::Gt => a > b,
                    CmpKind::GtE => a >= b,
                    _ => false,
                };
                return EvalOutcome::Const(ConstScalar::Bool(res));
            }
            EvalOutcome::Unknown
        }
        CmpKind::In | CmpKind::NotIn => {
            if !rt.is_iterable() {
                return EvalOutcome::AlwaysRaises {
                    code: 4002,
                    exc_type: "TypeError",
                    msg: format!("argument of type '{}' is not iterable", rt.py_name()),
                };
            }
            if rt == PyTypeTag::Str {
                if lt != PyTypeTag::Str {
                    return EvalOutcome::AlwaysRaises {
                        code: 4001,
                        exc_type: "TypeError",
                        msg: format!(
                            "'in <string>' requires string as left operand, not {}",
                            lt.py_name()
                        ),
                    };
                }
                if let (AbstractVal::Str(sub), AbstractVal::Str(hay)) = (lhs, rhs) {
                    let found = hay.contains(sub.as_str());
                    return EvalOutcome::Const(ConstScalar::Bool(if kind == CmpKind::In {
                        found
                    } else {
                        !found
                    }));
                }
            }
            EvalOutcome::Unknown
        }
    }
}

/// Evaluates Python truthiness `bool(val)` when statically known.
pub fn eval_truthy(val: &AbstractVal) -> Option<bool> {
    match val {
        AbstractVal::Int(k) => Some(*k != 0),
        AbstractVal::Float(f) => Some(*f != 0.0),
        AbstractVal::Bool(b) => Some(*b),
        AbstractVal::Str(s) => Some(!s.is_empty()),
        AbstractVal::Bytes(b) => Some(!b.is_empty()),
        AbstractVal::NoneVal => Some(false),
        AbstractVal::LiteralTuple(elems) => Some(!elems.is_empty()),
        AbstractVal::LiteralList { elems, mutated } if !mutated => Some(!elems.is_empty()),
        AbstractVal::LiteralDict {
            entries, mutated, ..
        } if !mutated => Some(!entries.is_empty()),
        AbstractVal::FinalType(PyTypeTag::NoneType) => Some(false),
        AbstractVal::FinalType(PyTypeTag::Func(_)) => Some(true),
        _ => None,
    }
}

/// Formats a constant scalar/string for `FormatValue { value, conversion, spec }` when `spec == ""`.
pub fn eval_format_value(val: &AbstractVal, conversion: i8, spec: &AbstractVal) -> Option<String> {
    let AbstractVal::Str(spec_str) = spec else {
        return None;
    };
    if !spec_str.is_empty() {
        return None;
    }
    // conversion: -1 = none, 115 ('s') = str, 114 ('r') = repr, 97 ('a') = ascii
    match conversion {
        -1 | 115 => match val {
            AbstractVal::Str(s) => Some(s.clone()),
            AbstractVal::Int(k) => Some(k.to_string()),
            AbstractVal::Float(f) => Some(format_py_float(*f)),
            AbstractVal::Bool(b) => Some(if *b { "True" } else { "False" }.to_owned()),
            AbstractVal::NoneVal => Some("None".to_owned()),
            _ => None,
        },
        114 => match val {
            AbstractVal::Str(s) => Some(format_py_str_repr(s)),
            AbstractVal::Int(k) => Some(k.to_string()),
            AbstractVal::Float(f) => Some(format_py_float(*f)),
            AbstractVal::Bool(b) => Some(if *b { "True" } else { "False" }.to_owned()),
            AbstractVal::NoneVal => Some("None".to_owned()),
            _ => None,
        },
        97 => match val {
            AbstractVal::Str(s) if s.is_ascii() => Some(format_py_str_repr(s)),
            AbstractVal::Int(k) => Some(k.to_string()),
            AbstractVal::Float(f) => Some(format_py_float(*f)),
            AbstractVal::Bool(b) => Some(if *b { "True" } else { "False" }.to_owned()),
            AbstractVal::NoneVal => Some("None".to_owned()),
            _ => None,
        },
        _ => None,
    }
}

/// Exact CPython `str(float)` formatting matching `pyc_rt::fmt::format_py_float`.
pub fn format_py_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    let neg = value.is_sign_negative();
    let abs = value.abs();
    if abs.is_infinite() {
        return if neg { "-inf" } else { "inf" }.to_owned();
    }
    if abs == 0.0 {
        return if neg { "-0.0" } else { "0.0" }.to_owned();
    }
    let sci = format!("{abs:e}");
    let Some((mantissa_str, exp_str)) = sci.split_once('e') else {
        return sci;
    };
    let Ok(exp) = exp_str.parse::<i32>() else {
        return sci;
    };
    let digits: String = mantissa_str.chars().filter(|&c| c != '.').collect();
    let mut out = String::with_capacity(digits.len() + 8);
    if neg {
        out.push('-');
    }
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let int_digits = (exp + 1) as usize;
            if int_digits >= digits.len() {
                out.push_str(&digits);
                for _ in 0..(int_digits - digits.len()) {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&digits[..int_digits]);
                out.push('.');
                out.push_str(&digits[int_digits..]);
            }
        } else {
            out.push_str("0.");
            for _ in 0..((-exp - 1) as usize) {
                out.push('0');
            }
            out.push_str(&digits);
        }
    } else {
        let mut chars = digits.chars();
        if let Some(first) = chars.next() {
            out.push(first);
        }
        let rest = chars.as_str();
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        if exp >= 0 {
            let _ = write!(out, "e+{exp:02}");
        } else {
            let _ = write!(out, "e-{:02}", exp.unsigned_abs());
        }
    }
    out
}

fn format_py_str_repr(s: &str) -> String {
    let use_double = s.contains('\'') && !s.contains('"');
    let quote = if use_double { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Evaluates `s[idx]` on a constant string (Unicode scalar indexing).
pub fn eval_str_getitem(s: &str, idx: i64) -> EvalOutcome {
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len() as i64;
    let resolved = if idx < 0 { len + idx } else { idx };
    if resolved < 0 || resolved >= len {
        return EvalOutcome::AlwaysRaises {
            code: 4005,
            exc_type: "IndexError",
            msg: "string index out of range".to_owned(),
        };
    }
    EvalOutcome::Const(ConstScalar::Str(chars[resolved as usize].to_string()))
}

/// Evaluates `s[start:stop:step]` on a constant string under exact Python slice rules.
pub fn eval_str_slice(
    s: &str,
    start: Option<i64>,
    stop: Option<i64>,
    step: Option<i64>,
) -> EvalOutcome {
    let step = step.unwrap_or(1);
    if step == 0 {
        return EvalOutcome::AlwaysRaises {
            code: 4005,
            exc_type: "ValueError",
            msg: "slice step cannot be zero".to_owned(),
        };
    }
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len() as i64;
    let mut out = String::new();
    if step > 0 {
        let mut st = start.unwrap_or(0);
        if st < 0 {
            st += len;
        }
        let st = st.clamp(0, len);
        let mut sp = stop.unwrap_or(len);
        if sp < 0 {
            sp += len;
        }
        let sp = sp.clamp(0, len);
        let mut i = st;
        while i < sp {
            out.push(chars[i as usize]);
            i = i.saturating_add(step);
        }
    } else {
        let mut st = start.unwrap_or(len - 1);
        if st < 0 {
            st += len;
        }
        let st = st.clamp(-1, len - 1);
        let mut sp = stop.unwrap_or(-len - 1);
        if sp < 0 {
            sp += len;
        }
        let sp = sp.clamp(-1, len - 1);
        let mut i = st;
        while i > sp {
            out.push(chars[i as usize]);
            i = i.saturating_add(step);
        }
    }
    EvalOutcome::Const(ConstScalar::Str(out))
}

/// Evaluates a finite in-domain `FloatUnaryMath(op, x)` at compile time.
pub fn eval_float_unary_math(op: MathUnaryOp, x: f64) -> Option<f64> {
    if !x.is_finite() {
        return None;
    }
    let res = match op {
        MathUnaryOp::Sin => x.sin(),
        MathUnaryOp::Cos => x.cos(),
        MathUnaryOp::Tan => x.tan(),
        MathUnaryOp::Exp => x.exp(),
        MathUnaryOp::Log => {
            if x <= 0.0 {
                return None;
            }
            x.ln()
        }
        MathUnaryOp::Floor => x.floor(),
        MathUnaryOp::Ceil => x.ceil(),
        MathUnaryOp::Fabs => x.abs(),
    };
    res.is_finite().then_some(res)
}
