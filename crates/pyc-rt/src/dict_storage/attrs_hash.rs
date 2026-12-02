//! `OrderedAttrMap`, `FastHash` hashing, and fast dictionary lookup paths.

#[allow(unused_imports)]
use super::*;

/// Declaration-ordered string-to-`PyVal` map with `O(1)` lookup (used for `PyClass` & `Module` attrs).
#[derive(Clone, Default, Debug)]
pub struct OrderedAttrMap {
    pub(super) entries: Vec<(String, PyVal)>,
    pub(super) index: FxHashMap<String, usize>,
}

impl OrderedAttrMap {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_vec(pairs: Vec<(String, PyVal)>) -> Self {
        let mut map = Self {
            entries: Vec::with_capacity(pairs.len()),
            index: FxHashMap::with_capacity_and_hasher(pairs.len(), Default::default()),
        };
        for (k, v) in pairs {
            map.set(k, v);
        }
        map
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<PyVal> {
        self.index.get(key).map(|&idx| self.entries[idx].1)
    }

    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    /// Sets `key -> val`, returning the previous value if `key` already existed.
    pub fn set(&mut self, key: String, val: PyVal) -> Option<PyVal> {
        if let Some(&idx) = self.index.get(&key) {
            Some(std::mem::replace(&mut self.entries[idx].1, val))
        } else {
            let idx = self.entries.len();
            self.index.insert(key.clone(), idx);
            self.entries.push((key, val));
            None
        }
    }

    /// Removes `key` while preserving declaration order of remaining attributes.
    pub fn remove(&mut self, key: &str) -> Option<PyVal> {
        let idx = self.index.remove(key)?;
        let (_, old) = self.entries.remove(idx);
        for (i, (k, _)) in self.entries.iter().enumerate().skip(idx) {
            self.index.insert(k.clone(), i);
        }
        Some(old)
    }

    #[inline]
    pub fn as_slice(&self) -> &[(String, PyVal)] {
        &self.entries
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<(String, PyVal)> {
        self.entries.clone()
    }

    pub fn push_unchecked(&mut self, key: String, val: PyVal) {
        let _ = self.set(key, val);
    }
}

impl Deref for OrderedAttrMap {
    type Target = [(String, PyVal)];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}

impl<'a> IntoIterator for &'a OrderedAttrMap {
    type Item = &'a (String, PyVal);
    type IntoIter = std::slice::Iter<'a, (String, PyVal)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

impl IntoIterator for OrderedAttrMap {
    type Item = (String, PyVal);
    type IntoIter = std::vec::IntoIter<(String, PyVal)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl From<Vec<(String, PyVal)>> for OrderedAttrMap {
    fn from(v: Vec<(String, PyVal)>) -> Self {
        Self::from_vec(v)
    }
}

// =========================================================================
// Deterministic CPython-Consistent Hashing & Fast Key Equality
// =========================================================================

#[inline]
pub(super) fn table_cap_for(items: usize) -> usize {
    let needed = (items.saturating_mul(3) / 2).saturating_add(1);
    needed.max(MIN_TABLE_CAP).next_power_of_two()
}

/// Fast avalanche mixer (SplitMix64 finalizer).
#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Fast 64-bit byte-slice hash (FxHash-style 64-bit word folding + finalizer).
#[inline]
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for c in chunks {
        let w = u64::from_le_bytes(*c);
        h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    for &b in rem {
        h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    mix64(h)
}

#[inline]
pub fn hash_i64(n: i64) -> u64 {
    mix64(n as u64)
}

#[inline]
pub fn hash_bigint(b: &BigInt) -> u64 {
    if let Some(n) = b.to_i64() {
        return hash_i64(n);
    }
    let (sign, digits) = b.to_bytes_le();
    let mut h = hash_bytes(&digits);
    if sign == num_bigint::Sign::Minus {
        h = mix64(!h);
    }
    h
}

#[inline]
pub fn hash_f64(f: f64) -> u64 {
    if f.is_nan() {
        return 0x7ff8_0000_0000_0001;
    }
    if f == 0.0 {
        return hash_i64(0);
    }
    // Preserve Python invariant: `1 == 1.0 == True` => `hash(1) == hash(1.0) == hash(True)`.
    if f.is_finite() && f.fract() == 0.0 {
        if f >= (i64::MIN as f64) && f < 9_223_372_036_854_775_808.0 {
            return hash_i64(f as i64);
        }
        // Large integral float: convert exact IEEE-754 mantissa * 2^exp into BigInt so
        // `hash(10**30) == hash(float(10**30))` holds whenever they compare equal.
        let bits = f.to_bits();
        let neg = (bits >> 63) != 0;
        let exp = ((bits >> 52) & 0x7ff) as i32 - 1023 - 52;
        let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
        if (0..=1024).contains(&exp) {
            let mut bi = BigInt::from(mantissa) << (exp as usize);
            if neg {
                bi = -bi;
            }
            return hash_bigint(&bi);
        }
    }
    mix64(f.to_bits() ^ 0x243f_6a88_85a3_08d3)
}

/// Result of attempting to hash a `PyVal` without releasing the runtime lock.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum FastHash {
    Hash(u64),
    Unhashable(&'static str),
    Slow,
}

/// Fast hash for non-heap inline values (`None`, `bool`, inline `int`, `float`).
#[inline]
pub fn inline_fast_hash(v: PyVal) -> Option<u64> {
    if v.as_obj().is_some() {
        return None;
    }
    if let Some(n) = v.as_inline_int() {
        return Some(hash_i64(n));
    }
    if let Some(b) = v.as_bool() {
        return Some(hash_i64(i64::from(b)));
    }
    if let Some(f) = v.as_float() {
        return Some(hash_f64(f));
    }
    if v.is_none() {
        return Some(0x9e37_79b9_7f4a_7c15);
    }
    Some(mix64(v.to_bits()))
}

/// Fast key equality for two non-heap inline values (returns `None` if either is a heap object).
#[inline]
pub fn inline_fast_key_eq(a: PyVal, b: PyVal) -> Option<bool> {
    if a == b {
        return Some(true);
    }
    if a.as_obj().is_some() || b.as_obj().is_some() {
        return None;
    }
    if a.is_none() || b.is_none() {
        return Some(false);
    }
    let a_int = a.as_inline_int().or_else(|| a.as_bool().map(i64::from));
    let b_int = b.as_inline_int().or_else(|| b.as_bool().map(i64::from));
    if let (Some(na), Some(nb)) = (a_int, b_int) {
        return Some(na == nb);
    }
    let a_f = a.as_float().or_else(|| a_int.map(|n| n as f64));
    let b_f = b.as_float().or_else(|| b_int.map(|n| n as f64));
    if let (Some(fa), Some(fb)) = (a_f, b_f) {
        if fa.is_nan() || fb.is_nan() {
            return Some(false);
        }
        return Some(fa == fb);
    }
    Some(false)
}

/// Computes a fast hash without calling user Python code when possible (zero global lock; immutable
/// key objects are read without any per-object lock).
#[inline]
pub fn fast_hash(v: PyVal) -> FastHash {
    if let Some(h) = inline_fast_hash(v) {
        return FastHash::Hash(h);
    }
    let Some(oid) = v.as_obj() else {
        return FastHash::Hash(mix64(v.to_bits()));
    };
    arena::with_obj(oid, |obj| match obj {
        PyObject::BigInt(b) => FastHash::Hash(hash_bigint(b)),
        PyObject::Complex(re, im) => {
            if *im == 0.0 {
                FastHash::Hash(hash_f64(*re))
            } else {
                FastHash::Hash(mix64(hash_f64(*re) ^ hash_f64(*im).wrapping_mul(1_000_003)))
            }
        }
        PyObject::Str(s) => FastHash::Hash(s.cached_hash()),
        PyObject::Bytes(b) => FastHash::Hash(hash_bytes(b)),
        PyObject::Tuple(elts) => {
            let mut acc: u64 = 0x3456_789a_bcde_f012 ^ (elts.len() as u64);
            for &e in elts {
                match fast_hash(e) {
                    FastHash::Hash(eh) => {
                        acc = mix64(acc.wrapping_mul(0x517c_c1b7_2722_0a95) ^ eh);
                    }
                    other => return other,
                }
            }
            FastHash::Hash(acc)
        }
        PyObject::Range { start, stop, step } => {
            let len = if (*step > 0 && *start < *stop) || (*step < 0 && *start > *stop) {
                if *step > 0 {
                    (*stop - *start - 1) / *step + 1
                } else {
                    (*start - *stop - 1) / (-*step) + 1
                }
            } else {
                0
            };
            let h = if len == 0 {
                hash_i64(0)
            } else if len == 1 {
                mix64(hash_i64(1) ^ hash_i64(*start))
            } else {
                mix64(hash_i64(len) ^ hash_i64(*start).rotate_left(17) ^ hash_i64(*step))
            };
            FastHash::Hash(h)
        }
        PyObject::List(_) => FastHash::Unhashable("list"),
        PyObject::Dict(_) => FastHash::Unhashable("dict"),
        PyObject::Set(_) => FastHash::Unhashable("set"),
        PyObject::DictView { kind, .. } => FastHash::Unhashable(kind.type_name()),
        PyObject::Slice { .. } => FastHash::Unhashable("slice"),
        PyObject::Instance(_) | PyObject::NativeObj { .. } => FastHash::Slow,
        _ => FastHash::Hash(mix64(oid.0 as u64)),
    })
    .unwrap_or_else(|| FastHash::Hash(mix64(oid.0 as u64)))
}

#[inline]
pub(super) fn is_custom_eq_object(v: PyVal) -> bool {
    v.as_obj().is_some_and(|id| {
        arena::with_obj(id, |o| {
            matches!(o, PyObject::Instance(_) | PyObject::NativeObj { .. })
        })
        .unwrap_or(false)
    })
}

/// Fast key equality (`Some(bool)` for built-in types, `None` when Python `__eq__` is needed).
pub fn fast_key_eq(a: PyVal, b: PyVal) -> Option<bool> {
    // In Python dict/set keys, identity (`a is b`) always implies key match (even for `float('nan')`).
    if a == b {
        return Some(true);
    }
    if is_custom_eq_object(a) || is_custom_eq_object(b) {
        return None;
    }

    // Fast numeric cross-type equality (`int` / `bool` / `float` / `BigInt`).
    if let (Some(na), Some(nb)) = (crate::heap::as_i64(a), crate::heap::as_i64(b)) {
        return Some(na == nb);
    }
    if !a.is_float()
        && !b.is_float()
        && let (Some(ia), Some(ib)) = (crate::heap::as_bigint(a), crate::heap::as_bigint(b))
    {
        return Some(ia == ib);
    }
    if (a.is_float() || b.is_float())
        && let (Some(fa), Some(fb)) = (crate::heap::as_f64(a), crate::heap::as_f64(b))
    {
        if fa.is_nan() || fb.is_nan() {
            return Some(false);
        }
        return Some(fa == fb);
    }
    if a.is_none() || b.is_none() {
        return Some(false);
    }
    let (Some(oa), Some(ob)) = (a.as_obj(), b.as_obj()) else {
        return Some(false);
    };
    arena::with_two_objs(oa, ob, |x, y| match (x, y) {
        (PyObject::Str(sa), PyObject::Str(sb)) => Some(sa == sb),
        (PyObject::Bytes(ba), PyObject::Bytes(bb)) => Some(ba == bb),
        (PyObject::BigInt(ia), PyObject::BigInt(ib)) => Some(ia == ib),
        (PyObject::Complex(ar, ai), PyObject::Complex(br, bi)) => Some(*ar == *br && *ai == *bi),
        (PyObject::Tuple(ta), PyObject::Tuple(tb)) => {
            if ta.len() != tb.len() {
                return Some(false);
            }
            for (&ea, &eb) in ta.iter().zip(tb.iter()) {
                match fast_key_eq(ea, eb) {
                    Some(true) => {}
                    Some(false) => return Some(false),
                    None => return None,
                }
            }
            Some(true)
        }
        _ => Some(false),
    })
    .unwrap_or(Some(false))
}

#[inline]
pub(super) fn hash_result_to_u64(res: PyVal) -> Option<u64> {
    crate::heap::as_i64(res)
        .map(|n| n as u64)
        .or_else(|| crate::heap::as_bigint(res).map(|b| hash_bigint(&b)))
}

/// Computes Python `hash(v)` (handling custom `__hash__`, `Tuple` of custom objects, and
/// `TypeError: unhashable type`). Returns `None` if an exception was set.
pub fn py_hash_u64(v: PyVal) -> Option<u64> {
    match fast_hash(v) {
        FastHash::Hash(h) => Some(h),
        FastHash::Unhashable(ty) => {
            raise_msg("TypeError", format!("unhashable type: '{ty}'"));
            None
        }
        FastHash::Slow => py_hash_slow(v),
    }
}

pub(super) fn py_hash_slow(v: PyVal) -> Option<u64> {
    enum Kind {
        Tuple(Vec<PyVal>),
        Native(Option<PyVal>),
        Inst(PyVal),
        Other,
    }
    let Some(oid) = v.as_obj() else {
        return Some(mix64(v.to_bits()));
    };
    let kind = arena::with_obj(oid, |o| match o {
        PyObject::Tuple(elts) => Kind::Tuple(elts.clone()),
        PyObject::NativeObj { attrs, .. } => {
            Kind::Native(attrs.iter().find(|(k, _)| k == "__hash__").map(|(_, f)| *f))
        }
        PyObject::Instance(inst) => Kind::Inst(inst.class),
        _ => Kind::Other,
    })
    .unwrap_or(Kind::Other);

    match kind {
        Kind::Tuple(elts) => {
            let mut acc: u64 = 0x3456_789a_bcde_f012 ^ (elts.len() as u64);
            for e in elts {
                let eh = py_hash_u64(e)?;
                acc = mix64(acc.wrapping_mul(0x517c_c1b7_2722_0a95) ^ eh);
            }
            Some(acc)
        }
        Kind::Native(Some(hfn)) => {
            if hfn.is_none() {
                raise_msg("TypeError", "unhashable type");
                return None;
            }
            let res = ops::call_value(hfn, &[], &[]);
            if ops::has_exc() {
                return None;
            }
            hash_result_to_u64(res)
        }
        Kind::Native(None) | Kind::Other => Some(mix64(oid.0 as u64)),
        Kind::Inst(cls) => {
            // User Instance: walk MRO. A class defining `__hash__` uses it (`None` => unhashable);
            // a class defining `__eq__` without `__hash__` is unhashable (CPython semantics).
            enum Plan {
                Call(PyVal),
                Unhashable(String),
                Identity,
            }
            let cname = cls
                .as_obj()
                .and_then(|cid| {
                    arena::with_obj(cid, |o| match o {
                        PyObject::Class(c) => Some(c.name.clone()),
                        _ => None,
                    })
                    .flatten()
                })
                .unwrap_or_else(|| "object".to_owned());
            let mut plan = Plan::Identity;
            for cur in crate::heap::class_mro_arena(cls) {
                let Some(cid) = cur.as_obj() else { continue };
                let found = arena::with_obj(cid, |o| match o {
                    PyObject::Class(mc) => {
                        if let Some(h) = mc.attrs.get("__hash__") {
                            Some(if h.is_none() {
                                Plan::Unhashable(cname.clone())
                            } else {
                                Plan::Call(h)
                            })
                        } else if mc.attrs.get("__eq__").is_some_and(|f| !f.is_none()) {
                            Some(Plan::Unhashable(cname.clone()))
                        } else {
                            None
                        }
                    }
                    _ => None,
                })
                .flatten();
                if let Some(p) = found {
                    plan = p;
                    break;
                }
            }
            match plan {
                Plan::Identity => Some(mix64(oid.0 as u64)),
                Plan::Unhashable(cname) => {
                    raise_msg("TypeError", format!("unhashable type: '{cname}'"));
                    None
                }
                Plan::Call(hfn) => {
                    let res = ops::call_value(hfn, &[v], &[]);
                    if ops::has_exc() {
                        return None;
                    }
                    if let Some(h) = hash_result_to_u64(res) {
                        Some(h)
                    } else {
                        raise_msg("TypeError", "__hash__ method should return an integer");
                        None
                    }
                }
            }
        }
    }
}

// =========================================================================
// High-Level Re-Entrancy-Safe Dict & Set Operations (O(1) Fast Path + Slow Fallback)
//
// Every operation acquires ONLY the target container's per-object critical section (never a
// global runtime lock), so independent containers scale linearly across CPU cores.
// =========================================================================

#[derive(Copy, Clone)]
pub(crate) enum FastPathErr {
    NotDict,
    Unhashable(&'static str),
    Slow(Option<u64>),
}

#[inline]
pub(super) fn with_dict<R: Default>(did: ObjId, f: impl FnOnce(&PyDict) -> R) -> R {
    arena::with_obj(did, |o| match o {
        PyObject::Dict(d) => f(d),
        _ => R::default(),
    })
    .unwrap_or_default()
}

#[inline]
pub(super) fn with_set<R: Default>(sid: ObjId, f: impl FnOnce(&PySet) -> R) -> R {
    arena::with_obj(sid, |o| match o {
        PyObject::Set(s) => f(s),
        _ => R::default(),
    })
    .unwrap_or_default()
}

#[inline]
pub(super) fn dict_version_or(did: ObjId, fallback: u64) -> u64 {
    arena::with_obj(did, |o| match o {
        PyObject::Dict(d) => d.version,
        _ => fallback,
    })
    .unwrap_or(fallback)
}

#[inline]
pub(super) fn set_version_or(sid: ObjId, fallback: u64) -> u64 {
    arena::with_obj(sid, |o| match o {
        PyObject::Set(s) => s.version,
        _ => fallback,
    })
    .unwrap_or(fallback)
}

/// Lock-held O(1) dictionary lookup on an already-borrowed `&PyDict`.
#[inline]
pub(crate) fn dict_get_in(d: &PyDict, key: PyVal) -> Result<Option<PyVal>, FastPathErr> {
    match fast_hash(key) {
        FastHash::Hash(h) => match d.find_entry_fast(h, key) {
            Ok(Some(idx)) => Ok(Some(d.entries[idx].val)),
            Ok(None) => Ok(None),
            Err(SlowPath) => Err(FastPathErr::Slow(Some(h))),
        },
        FastHash::Unhashable(ty) => Err(FastPathErr::Unhashable(ty)),
        FastHash::Slow => Err(FastPathErr::Slow(None)),
    }
}

/// Finishes a `dict_get_in` call outside any container lock (handles `TypeError` / slow `__eq__`).
#[inline]
pub(crate) fn dict_get_finish(
    did: ObjId,
    key: PyVal,
    fast: Result<Option<PyVal>, FastPathErr>,
) -> Result<Option<PyVal>, PyExc> {
    match fast {
        Ok(res) => Ok(res),
        Err(FastPathErr::NotDict) => Ok(None),
        Err(FastPathErr::Unhashable(ty)) => {
            raise_msg("TypeError", format!("unhashable type: '{ty}'"));
            Err(PyExc)
        }
        Err(FastPathErr::Slow(known_hash)) => {
            let hash = match known_hash {
                Some(h) => h,
                None => py_hash_u64(key).ok_or(PyExc)?,
            };
            dict_get_slow(did, hash, key)
        }
    }
}

/// O(1) dictionary lookup (`d.get(key)`). Returns `Ok(Some(val))`, `Ok(None)`, or `Err(PyExc)` on exception.
#[inline]
pub fn dict_get(did: ObjId, key: PyVal) -> Result<Option<PyVal>, PyExc> {
    let fast = arena::with_obj(did, |o| match o {
        PyObject::Dict(d) => dict_get_in(d, key),
        _ => Err(FastPathErr::NotDict),
    })
    .unwrap_or(Err(FastPathErr::NotDict));
    dict_get_finish(did, key, fast)
}

pub(super) fn dict_get_slow(did: ObjId, hash: u64, key: PyVal) -> Result<Option<PyVal>, PyExc> {
    // Re-entrant probe loop: snapshot candidate `(ek, val)` matching `hash` and call `ops::py_eq`
    // outside any lock.
    for _retry in 0..8 {
        let (ver, candidates): (u64, Vec<(PyVal, PyVal)>) = with_dict(did, |d| {
            if d.len == 0 || d.indices.is_empty() {
                return (d.version, Vec::new());
            }
            let mask = (d.indices.len() - 1) as u64;
            let mut i = hash & mask;
            let mut perturb = hash;
            let mut cands = Vec::new();
            loop {
                let slot = d.indices[i as usize];
                if slot == EMPTY_SLOT {
                    break;
                }
                if slot >= 0 {
                    let e = &d.entries[slot as usize];
                    if e.hash == hash
                        && let Some(ek) = e.key
                    {
                        cands.push((ek, e.val));
                    }
                }
                perturb >>= 5;
                i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
            }
            (d.version, cands)
        });
        for (ek, ev) in candidates {
            if ek == key || ops::py_eq(ek, key) {
                if ops::has_exc() {
                    return Err(PyExc);
                }
                return Ok(Some(ev));
            }
            if ops::has_exc() {
                return Err(PyExc);
            }
            if dict_version_or(did, ver) != ver {
                break; // Dict mutated during `__eq__`; restart probe cleanly.
            }
        }
        if dict_version_or(did, ver) == ver {
            return Ok(None);
        }
    }
    Ok(None)
}
