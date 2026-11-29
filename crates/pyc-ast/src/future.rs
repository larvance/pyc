//! `from __future__ import ...` flag representation and Python 3.0–3.14 feature registry.

use pyc_source::PythonVersion;

/// Bitset of active `from __future__ import` directives in a module.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Default, Debug)]
pub struct FutureFlags(u16);

impl FutureFlags {
    /// No future flags active.
    pub const EMPTY: Self = Self(0);
    /// `nested_scopes` (Python 2.1, mandatory 2.2+).
    pub const NESTED_SCOPES: Self = Self(1 << 0);
    /// `generators` (Python 2.2, mandatory 2.3+).
    pub const GENERATORS: Self = Self(1 << 1);
    /// `division` (Python 2.2, mandatory 3.0+).
    pub const DIVISION: Self = Self(1 << 2);
    /// `absolute_import` (Python 2.5, mandatory 3.0+).
    pub const ABSOLUTE_IMPORT: Self = Self(1 << 3);
    /// `with_statement` (Python 2.5, mandatory 2.6+).
    pub const WITH_STATEMENT: Self = Self(1 << 4);
    /// `print_function` (Python 2.6, mandatory 3.0+).
    pub const PRINT_FUNCTION: Self = Self(1 << 5);
    /// `unicode_literals` (Python 2.6, mandatory 3.0+).
    pub const UNICODE_LITERALS: Self = Self(1 << 6);
    /// `barry_as_FLUFL` (PEP 401, Python 3.1+ — enables `<>` and rejects `!=`).
    pub const BARRY_AS_FLUFL: Self = Self(1 << 7);
    /// `generator_stop` (PEP 479, Python 3.5+, mandatory 3.7+).
    pub const GENERATOR_STOP: Self = Self(1 << 8);
    /// `annotations` (PEP 563, Python 3.7+).
    pub const ANNOTATIONS: Self = Self(1 << 9);

    /// Returns `true` if all bits in `flag` are set.
    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Sets all bits in `flag`.
    #[inline]
    pub const fn union(self, flag: Self) -> Self {
        Self(self.0 | flag.0)
    }

    /// Inserts `flag` in place.
    #[inline]
    pub fn insert(&mut self, flag: Self) {
        self.0 |= flag.0;
    }

    /// Returns `true` if `barry_as_FLUFL` is active (`<>` replaces `!=`).
    #[inline]
    pub const fn barry_as_flufl(self) -> bool {
        self.contains(Self::BARRY_AS_FLUFL)
    }

    /// Returns `true` if `from __future__ import annotations` is active.
    #[inline]
    pub const fn annotations(self) -> bool {
        self.contains(Self::ANNOTATIONS)
    }
}

/// Resolution result for a `from __future__ import <name>` feature lookup.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum FutureFeatureLookup {
    /// Recognized future feature with its flag bit and minimum Python 3.x version.
    Known {
        flag: FutureFlags,
        min_version: PythonVersion,
    },
    /// The classic CPython easter egg `from __future__ import braces` (`SyntaxError: not a chance`).
    BracesEasterEgg,
    /// Unrecognized future feature name.
    Unknown,
}

/// Resolves a `from __future__ import <name>` identifier across Python 3.0–3.14.
pub fn lookup_future_feature(name: &str) -> FutureFeatureLookup {
    match name {
        "nested_scopes" => FutureFeatureLookup::Known {
            flag: FutureFlags::NESTED_SCOPES,
            min_version: PythonVersion::Py30,
        },
        "generators" => FutureFeatureLookup::Known {
            flag: FutureFlags::GENERATORS,
            min_version: PythonVersion::Py30,
        },
        "division" => FutureFeatureLookup::Known {
            flag: FutureFlags::DIVISION,
            min_version: PythonVersion::Py30,
        },
        "absolute_import" => FutureFeatureLookup::Known {
            flag: FutureFlags::ABSOLUTE_IMPORT,
            min_version: PythonVersion::Py30,
        },
        "with_statement" => FutureFeatureLookup::Known {
            flag: FutureFlags::WITH_STATEMENT,
            min_version: PythonVersion::Py30,
        },
        "print_function" => FutureFeatureLookup::Known {
            flag: FutureFlags::PRINT_FUNCTION,
            min_version: PythonVersion::Py30,
        },
        "unicode_literals" => FutureFeatureLookup::Known {
            flag: FutureFlags::UNICODE_LITERALS,
            min_version: PythonVersion::Py30,
        },
        "barry_as_FLUFL" => FutureFeatureLookup::Known {
            flag: FutureFlags::BARRY_AS_FLUFL,
            min_version: PythonVersion::Py31,
        },
        "generator_stop" => FutureFeatureLookup::Known {
            flag: FutureFlags::GENERATOR_STOP,
            min_version: PythonVersion::Py35,
        },
        "annotations" => FutureFeatureLookup::Known {
            flag: FutureFlags::ANNOTATIONS,
            min_version: PythonVersion::Py37,
        },
        "braces" => FutureFeatureLookup::BracesEasterEgg,
        _ => FutureFeatureLookup::Unknown,
    }
}
