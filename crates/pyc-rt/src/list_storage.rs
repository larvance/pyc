//! Phase 14 Adaptive Homogeneous List Storage (`PyList` / `ListStorage`) & Zero-Copy Buffer Pinning.
//!
//! Python lists created from homogeneous scalars (`[True] * 500_000`, `[0.0] * N`, `[0] * N`,
//! `[i for i in range(N)]`) automatically use dense unboxed backing storage (`Vec<u8>`, `Vec<f64>`,
//! `Vec<i64>`) with zero refcounting overhead and zero GC traversal cost. Any heterogeneous store or
//! append transparently widens the list in-place to `ListStorage::Dyn(Vec<PyVal>)`.

use num_bigint::BigInt;

use crate::heap::PyObject;
use crate::hooks::acquire_buffer_view_nocopy;
use crate::val::PyVal;

/// Adaptive backing storage for Python `list` objects.
#[derive(Clone, Debug, Default)]
pub enum ListStorage {
    #[default]
    Empty,
    Int64(Vec<i64>),
    Float64(Vec<f64>),
    Bool(Vec<u8>),
    Dyn(Vec<PyVal>),
}

/// Homogeneous-specialized Python `list` with automatic deopt-on-heterogeneous-store.
#[derive(Clone, Debug, Default)]
pub struct PyList {
    pub storage: ListStorage,
}

/// Element kind tag for `IrOp::PinBuffer` / `pyc_rt_pin_buffer`.
pub const BUF_KIND_BOOL: u8 = 0;
pub const BUF_KIND_I64: u8 = 1;
pub const BUF_KIND_F64: u8 = 2;
pub const BUF_KIND_U8: u8 = 3;
pub const BUF_KIND_I32: u8 = 4;
pub const BUF_KIND_F32: u8 = 5;

impl PyList {
    #[inline]
    pub const fn new() -> Self {
        Self {
            storage: ListStorage::Empty,
        }
    }

    /// Constructs a `PyList` from boxed `PyVal` items, auto-specializing homogeneous scalar lists.
    pub fn from_vals(vals: Vec<PyVal>) -> Self {
        if vals.is_empty() {
            return Self::new();
        }
        let first = vals[0];
        if first.as_bool().is_some() && vals.iter().all(|v| v.as_bool().is_some()) {
            let mut out = Vec::with_capacity(vals.len());
            for v in vals {
                out.push(u8::from(v.as_bool().unwrap_or(false)));
            }
            return Self {
                storage: ListStorage::Bool(out),
            };
        }
        if first.as_inline_int().is_some() && vals.iter().all(|v| v.as_inline_int().is_some()) {
            let mut out = Vec::with_capacity(vals.len());
            for v in vals {
                out.push(v.as_inline_int().unwrap_or(0));
            }
            return Self {
                storage: ListStorage::Int64(out),
            };
        }
        if first.is_float() && vals.iter().all(|v| v.is_float()) {
            let mut out = Vec::with_capacity(vals.len());
            for v in vals {
                out.push(v.as_float().unwrap_or(0.0));
            }
            return Self {
                storage: ListStorage::Float64(out),
            };
        }
        Self {
            storage: ListStorage::Dyn(vals),
        }
    }

    /// Creates a dense homogeneous `Vec<f64>`-backed list directly.
    #[inline]
    pub fn from_f64_vec(v: Vec<f64>) -> Self {
        if v.is_empty() {
            Self::new()
        } else {
            Self {
                storage: ListStorage::Float64(v),
            }
        }
    }

    /// Creates a dense homogeneous `Vec<i64>`-backed list directly.
    #[inline]
    pub fn from_i64_vec(v: Vec<i64>) -> Self {
        if v.is_empty() {
            Self::new()
        } else {
            Self {
                storage: ListStorage::Int64(v),
            }
        }
    }

    /// Creates a dense homogeneous `Vec<u8>` bool-backed list directly.
    #[inline]
    pub fn from_bool_vec(v: Vec<u8>) -> Self {
        if v.is_empty() {
            Self::new()
        } else {
            Self {
                storage: ListStorage::Bool(v),
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match &self.storage {
            ListStorage::Empty => 0,
            ListStorage::Int64(v) => v.len(),
            ListStorage::Float64(v) => v.len(),
            ListStorage::Bool(v) => v.len(),
            ListStorage::Dyn(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn clear(&mut self) {
        self.storage = ListStorage::Empty;
    }

    /// Visits every GC-traceable child `PyVal` (no-op for unboxed homogeneous scalar lists!).
    #[inline]
    pub fn visit_children(&self, mut f: impl FnMut(PyVal)) {
        if let ListStorage::Dyn(v) = &self.storage {
            for &item in v {
                f(item);
            }
        }
    }

    /// Returns whether the list holds unboxed scalar storage (for diagnostics & tests).
    #[inline]
    pub fn storage_tag(&self) -> &'static str {
        match &self.storage {
            ListStorage::Empty => "empty",
            ListStorage::Int64(_) => "i64",
            ListStorage::Float64(_) => "f64",
            ListStorage::Bool(_) => "bool",
            ListStorage::Dyn(_) => "dyn",
        }
    }

    /// Reads element at `idx`, returning `Ok(PyVal)` or `Err(i64)` when an out-of-48-bit `i64`
    /// requires a `BigInt` heap allocation from the caller's `RuntimeState`.
    #[inline]
    pub fn get_raw(&self, idx: usize) -> Option<Result<PyVal, i64>> {
        match &self.storage {
            ListStorage::Empty => None,
            ListStorage::Bool(v) => v.get(idx).map(|&b| Ok(PyVal::from_bool(b != 0))),
            ListStorage::Float64(v) => v.get(idx).map(|&f| Ok(PyVal::from_float(f))),
            ListStorage::Int64(v) => v.get(idx).map(|&i| PyVal::try_from_inline_int(i).ok_or(i)),
            ListStorage::Dyn(v) => v.get(idx).copied().map(Ok),
        }
    }

    /// Converts the list to boxed `Vec<PyVal>` using `alloc_bigint` for any >48-bit `i64` elements.
    pub fn to_vals_with(&self, mut alloc_bigint: impl FnMut(BigInt) -> PyVal) -> Vec<PyVal> {
        match &self.storage {
            ListStorage::Empty => Vec::new(),
            ListStorage::Bool(v) => v.iter().map(|&b| PyVal::from_bool(b != 0)).collect(),
            ListStorage::Float64(v) => v.iter().map(|&f| PyVal::from_float(f)).collect(),
            ListStorage::Int64(v) => v
                .iter()
                .map(|&i| {
                    PyVal::try_from_inline_int(i).unwrap_or_else(|| alloc_bigint(BigInt::from(i)))
                })
                .collect(),
            ListStorage::Dyn(v) => v.clone(),
        }
    }

    /// Converts the list to boxed `Vec<PyVal>` for inline-safe read-only snapshots.
    /// Returns `Err(Vec<i64>)` only if an `Int64` element exceeds 48-bit inline NaN-box width.
    pub fn try_to_vals_inline(&self) -> Result<Vec<PyVal>, Vec<i64>> {
        match &self.storage {
            ListStorage::Empty => Ok(Vec::new()),
            ListStorage::Bool(v) => Ok(v.iter().map(|&b| PyVal::from_bool(b != 0)).collect()),
            ListStorage::Float64(v) => Ok(v.iter().map(|&f| PyVal::from_float(f)).collect()),
            ListStorage::Int64(v) => {
                let mut out = Vec::with_capacity(v.len());
                for &i in v {
                    if let Some(pv) = PyVal::try_from_inline_int(i) {
                        out.push(pv);
                    } else {
                        return Err(v.clone());
                    }
                }
                Ok(out)
            }
            ListStorage::Dyn(v) => Ok(v.clone()),
        }
    }

    /// Widens storage in-place to `ListStorage::Dyn(Vec<PyVal>)` and returns `&mut Vec<PyVal>`.
    pub fn widen_to_dyn_with(
        &mut self,
        mut alloc_bigint: impl FnMut(BigInt) -> PyVal,
    ) -> &mut Vec<PyVal> {
        if !matches!(self.storage, ListStorage::Dyn(_)) {
            let dyn_vec = self.to_vals_with(&mut alloc_bigint);
            self.storage = ListStorage::Dyn(dyn_vec);
        }
        match &mut self.storage {
            ListStorage::Dyn(v) => v,
            _ => unreachable!(),
        }
    }

    /// Appends `val`, preserving homogeneous storage when compatible and widening on mismatch.
    pub fn push_val_with(&mut self, val: PyVal, alloc_bigint: impl FnMut(BigInt) -> PyVal) {
        match &mut self.storage {
            ListStorage::Empty => {
                if let Some(b) = val.as_bool() {
                    self.storage = ListStorage::Bool(vec![u8::from(b)]);
                } else if let Some(i) = val.as_inline_int() {
                    self.storage = ListStorage::Int64(vec![i]);
                } else if let Some(f) = val.as_float() {
                    self.storage = ListStorage::Float64(vec![f]);
                } else {
                    self.storage = ListStorage::Dyn(vec![val]);
                }
            }
            ListStorage::Bool(v) => {
                if let Some(b) = val.as_bool() {
                    v.push(u8::from(b));
                } else {
                    self.widen_to_dyn_with(alloc_bigint).push(val);
                }
            }
            ListStorage::Int64(v) => {
                if let Some(i) = val.as_inline_int() {
                    v.push(i);
                } else {
                    self.widen_to_dyn_with(alloc_bigint).push(val);
                }
            }
            ListStorage::Float64(v) => {
                if let Some(f) = val.as_float() {
                    v.push(f);
                } else {
                    self.widen_to_dyn_with(alloc_bigint).push(val);
                }
            }
            ListStorage::Dyn(v) => v.push(val),
        }
    }

    /// Sets element `idx = val`, preserving homogeneous storage when matching and widening to `Dyn`
    /// on any heterogeneous store. Returns the previous `PyVal` only when `Dyn` (for `dec_ref`).
    pub fn set_val_with(
        &mut self,
        idx: usize,
        val: PyVal,
        alloc_bigint: impl FnMut(BigInt) -> PyVal,
    ) -> Option<PyVal> {
        match &mut self.storage {
            ListStorage::Bool(v) => {
                if let Some(b) = val.as_bool() {
                    v[idx] = u8::from(b);
                    None
                } else {
                    let dv = self.widen_to_dyn_with(alloc_bigint);
                    let old = std::mem::replace(&mut dv[idx], val);
                    Some(old)
                }
            }
            ListStorage::Int64(v) => {
                if let Some(i) = val.as_inline_int() {
                    v[idx] = i;
                    None
                } else {
                    let dv = self.widen_to_dyn_with(alloc_bigint);
                    let old = std::mem::replace(&mut dv[idx], val);
                    Some(old)
                }
            }
            ListStorage::Float64(v) => {
                if let Some(f) = val.as_float() {
                    v[idx] = f;
                    None
                } else {
                    let dv = self.widen_to_dyn_with(alloc_bigint);
                    let old = std::mem::replace(&mut dv[idx], val);
                    Some(old)
                }
            }
            ListStorage::Dyn(v) => {
                let old = std::mem::replace(&mut v[idx], val);
                Some(old)
            }
            ListStorage::Empty => None,
        }
    }

    /// Pops element at `idx`, returning `Ok(PyVal)` or `Err(i64)` (needs `BigInt` alloc).
    pub fn remove_at(&mut self, idx: usize) -> Option<Result<PyVal, i64>> {
        if idx >= self.len() {
            return None;
        }
        let res = match &mut self.storage {
            ListStorage::Empty => return None,
            ListStorage::Bool(v) => Ok(PyVal::from_bool(v.remove(idx) != 0)),
            ListStorage::Float64(v) => Ok(PyVal::from_float(v.remove(idx))),
            ListStorage::Int64(v) => {
                let i = v.remove(idx);
                PyVal::try_from_inline_int(i).ok_or(i)
            }
            ListStorage::Dyn(v) => Ok(v.remove(idx)),
        };
        Some(res)
    }

    /// Reverses the list in-place without widening homogeneous storage.
    pub fn reverse(&mut self) {
        match &mut self.storage {
            ListStorage::Empty => {}
            ListStorage::Int64(v) => v.reverse(),
            ListStorage::Float64(v) => v.reverse(),
            ListStorage::Bool(v) => v.reverse(),
            ListStorage::Dyn(v) => v.reverse(),
        }
    }

    /// Repeats the list `times` times while preserving homogeneous storage (`[True] * N`, `[0.0] * N`).
    pub fn repeat(&self, times: usize) -> Self {
        if times == 0 || self.is_empty() {
            return Self::new();
        }
        match &self.storage {
            ListStorage::Empty => Self::new(),
            ListStorage::Bool(v) => {
                if v.len() == 1 {
                    Self {
                        storage: ListStorage::Bool(vec![v[0]; times]),
                    }
                } else {
                    let mut out = Vec::with_capacity(v.len().saturating_mul(times));
                    for _ in 0..times {
                        out.extend_from_slice(v);
                    }
                    Self {
                        storage: ListStorage::Bool(out),
                    }
                }
            }
            ListStorage::Int64(v) => {
                if v.len() == 1 {
                    Self {
                        storage: ListStorage::Int64(vec![v[0]; times]),
                    }
                } else {
                    let mut out = Vec::with_capacity(v.len().saturating_mul(times));
                    for _ in 0..times {
                        out.extend_from_slice(v);
                    }
                    Self {
                        storage: ListStorage::Int64(out),
                    }
                }
            }
            ListStorage::Float64(v) => {
                if v.len() == 1 {
                    Self {
                        storage: ListStorage::Float64(vec![v[0]; times]),
                    }
                } else {
                    let mut out = Vec::with_capacity(v.len().saturating_mul(times));
                    for _ in 0..times {
                        out.extend_from_slice(v);
                    }
                    Self {
                        storage: ListStorage::Float64(out),
                    }
                }
            }
            ListStorage::Dyn(v) => {
                let mut out = Vec::with_capacity(v.len().saturating_mul(times));
                for _ in 0..times {
                    out.extend_from_slice(v);
                }
                Self {
                    storage: ListStorage::Dyn(out),
                }
            }
        }
    }

    /// Concatenates two `PyList`s while preserving homogeneous storage when compatible.
    pub fn concat_with(&self, other: &Self, mut alloc_bigint: impl FnMut(BigInt) -> PyVal) -> Self {
        match (&self.storage, &other.storage) {
            (ListStorage::Empty, _) => other.clone(),
            (_, ListStorage::Empty) => self.clone(),
            (ListStorage::Bool(a), ListStorage::Bool(b)) => {
                let mut out = Vec::with_capacity(a.len() + b.len());
                out.extend_from_slice(a);
                out.extend_from_slice(b);
                Self {
                    storage: ListStorage::Bool(out),
                }
            }
            (ListStorage::Int64(a), ListStorage::Int64(b)) => {
                let mut out = Vec::with_capacity(a.len() + b.len());
                out.extend_from_slice(a);
                out.extend_from_slice(b);
                Self {
                    storage: ListStorage::Int64(out),
                }
            }
            (ListStorage::Float64(a), ListStorage::Float64(b)) => {
                let mut out = Vec::with_capacity(a.len() + b.len());
                out.extend_from_slice(a);
                out.extend_from_slice(b);
                Self {
                    storage: ListStorage::Float64(out),
                }
            }
            _ => {
                let mut out = self.to_vals_with(&mut alloc_bigint);
                out.extend(other.to_vals_with(&mut alloc_bigint));
                Self {
                    storage: ListStorage::Dyn(out),
                }
            }
        }
    }

    /// Slices elements by resolved indices while preserving homogeneous storage.
    pub fn slice_by_indices(&self, indices: &[usize]) -> Self {
        if indices.is_empty() {
            return Self::new();
        }
        match &self.storage {
            ListStorage::Empty => Self::new(),
            ListStorage::Bool(v) => Self {
                storage: ListStorage::Bool(indices.iter().map(|&i| v[i]).collect()),
            },
            ListStorage::Int64(v) => Self {
                storage: ListStorage::Int64(indices.iter().map(|&i| v[i]).collect()),
            },
            ListStorage::Float64(v) => Self {
                storage: ListStorage::Float64(indices.iter().map(|&i| v[i]).collect()),
            },
            ListStorage::Dyn(v) => Self {
                storage: ListStorage::Dyn(indices.iter().map(|&i| v[i]).collect()),
            },
        }
    }

    /// Zero-index-buffer contiguous `step == 1` slice copy (`a[lo:hi]`) preserving homogeneous
    /// storage via direct `memcpy` (`to_vec()`).
    pub fn slice_contiguous(&self, start: usize, stop: usize) -> Self {
        if start >= stop {
            return Self::new();
        }
        match &self.storage {
            ListStorage::Empty => Self::new(),
            ListStorage::Bool(v) => Self {
                storage: ListStorage::Bool(v[start..stop].to_vec()),
            },
            ListStorage::Int64(v) => Self {
                storage: ListStorage::Int64(v[start..stop].to_vec()),
            },
            ListStorage::Float64(v) => Self {
                storage: ListStorage::Float64(v[start..stop].to_vec()),
            },
            ListStorage::Dyn(v) => Self {
                storage: ListStorage::Dyn(v[start..stop].to_vec()),
            },
        }
    }

    /// Returns a direct raw mutable pointer + element count when backing storage matches `kind`.
    pub fn pin_raw(&mut self, kind: u8) -> Option<(usize, usize)> {
        match (&mut self.storage, kind) {
            (ListStorage::Empty, BUF_KIND_BOOL | BUF_KIND_I64 | BUF_KIND_F64) => Some((8, 0)),
            (ListStorage::Bool(v), BUF_KIND_BOOL) => Some((v.as_mut_ptr() as usize, v.len())),
            (ListStorage::Int64(v), BUF_KIND_I64) => Some((v.as_mut_ptr() as usize, v.len())),
            (ListStorage::Float64(v), BUF_KIND_F64) => Some((v.as_mut_ptr() as usize, v.len())),
            _ => None,
        }
    }
}

/// Runtime helper for `IrOp::PinBuffer`: pins a homogeneous `PyList`, `bytes`, or contiguous
/// 1D `Py_buffer`/`memoryview`/`array.array` into `(raw_ptr, element_len)`.
/// Returns `None` if the container is incompatible (caller smoothly falls back to dynamic loop!).
pub fn pin_buffer(container: PyVal, kind: u8, writable: bool) -> Option<(usize, usize)> {
    let oid = container.as_obj()?;

    // 1. Fast path: `PyObject::List` or `PyObject::Bytes` directly on our pinned slab heap!
    let direct = crate::arena::with_obj_mut(oid, |o| match o {
        PyObject::List(pl) => Some(pl.pin_raw(kind)),
        _ => None,
    })
    .flatten()
    .or_else(|| {
        crate::arena::with_obj(oid, |o| match o {
            PyObject::Bytes(bs) if kind == BUF_KIND_U8 && !writable => {
                let ptr = if bs.is_empty() {
                    8
                } else {
                    bs.as_ptr() as usize
                };
                Some(Some((ptr, bs.len())))
            }
            _ => None,
        })
        .flatten()
    });
    if let Some(res) = direct {
        return res;
    }

    // 2. Native `NdTensor` zero-copy C-contiguous path:
    if let Some(view) = crate::dlpack::acquire_nd_buffer_view(container, writable)
        && view.ptr != 0
        && view.is_c_contiguous()
    {
        let expected_dtype = match kind {
            BUF_KIND_BOOL => Some(crate::dlpack::NdDtype::Bool),
            BUF_KIND_U8 => Some(crate::dlpack::NdDtype::U8),
            BUF_KIND_I32 => Some(crate::dlpack::NdDtype::I32),
            BUF_KIND_F32 => Some(crate::dlpack::NdDtype::F32),
            BUF_KIND_I64 => Some(crate::dlpack::NdDtype::I64),
            BUF_KIND_F64 => Some(crate::dlpack::NdDtype::F64),
            _ => None,
        };
        if expected_dtype == Some(view.dtype) {
            return Some((view.ptr, view.total_elems()));
        }
    }

    // 3. Buffer Protocol path (`memoryview`, `array.array`, Phase 10/11 C extensions, NumPy):
    let view = acquire_buffer_view_nocopy(container)?;
    if writable && view.readonly {
        return None;
    }
    if view.ndim != 1 || view.ptr == 0 {
        return None;
    }
    let expected_itemsize = match kind {
        BUF_KIND_BOOL | BUF_KIND_U8 => 1usize,
        BUF_KIND_I32 | BUF_KIND_F32 => 4usize,
        BUF_KIND_I64 | BUF_KIND_F64 => 8usize,
        _ => return None,
    };
    if view.itemsize != expected_itemsize {
        return None;
    }
    if view.strides.first().copied() != Some(expected_itemsize as isize) {
        return None;
    }
    let fmt = view
        .format
        .strip_prefix(['@', '=', '<'])
        .unwrap_or(&view.format);
    let fmt_ok = match kind {
        BUF_KIND_BOOL => fmt == "?",
        BUF_KIND_U8 => fmt == "B",
        BUF_KIND_I32 => fmt == "i",
        BUF_KIND_F32 => fmt == "f",
        BUF_KIND_I64 => fmt == "q" || fmt == "l",
        BUF_KIND_F64 => fmt == "d",
        _ => false,
    };
    if !fmt_ok {
        return None;
    }
    let count = view.len / expected_itemsize;
    Some((view.ptr, count))
}

/// Converts a `PyList` inside `RuntimeState` to boxed `Vec<PyVal>` without mutex re-entrancy.
pub fn list_to_vals_in_rt(oid: crate::val::ObjId) -> Option<Vec<PyVal>> {
    // Fast inline read path (zero heap allocation when all ints fit 48-bit).
    let fast = (if let Some(PyObject::List(pl)) = &crate::arena::snap(oid) {
        Some(pl.try_to_vals_inline())
    } else {
        None
    })?;
    match fast {
        Ok(vals) => Some(vals),
        Err(raw_i64s) => Some(raw_i64s.into_iter().map(crate::heap::make_int).collect()),
    }
}
