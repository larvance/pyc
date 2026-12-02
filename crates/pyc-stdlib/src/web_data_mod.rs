//! Phase 35 Web Data, Markup, Network & Crypto Stdlib (100% pure safe Rust):
//! - `email`, `email.message`, `email.parser`, `email.policy`, `email.utils`
//! - `xml`, `xml.etree`, `xml.etree.ElementTree`
//! - `html`, `html.parser`, `html.entities`
//! - `ipaddress`
//! - `uuid`
//! - `secrets`
//! - `hmac`

use std::collections::HashMap;
use std::io::Read;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use num_bigint::BigInt;
use num_traits::ToPrimitive;

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, as_bigint, make_bigint, with_rt};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::data_mod::{B64_URL, b64_dec, b64_enc, compute_hash_bytes, md5_bytes, sha1_bytes};
use crate::{
    KeepVal, as_bytes_exact, as_i64, as_str_exact, collect_seq, ensure_exc_subclass,
    extract_payload, kw_get, make_fn, make_module, make_native_obj, make_native_obj_with,
    py_bytes_val, py_dict_val, py_int_val, py_list_val, py_str_val, py_tuple_val, raise_exc,
};

type BoundMethodFn = Arc<dyn Fn(PyVal, &[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync>;

fn make_method_desc(mname: &'static str, f: BoundMethodFn) -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));
    let get_fn = make_fn("__get__", move |args, _| {
        let inst = args.get(1).copied().unwrap_or(PyVal::NONE);
        if inst.is_none() {
            let fa = Arc::clone(&f);
            return make_fn(mname, move |cargs, ckw| {
                let Some(&self_v) = cargs.first() else {
                    return raise_exc("TypeError", "missing self argument");
                };
                fa(self_v, &cargs[1..], ckw)
            });
        }
        let fa = Arc::clone(&f);
        let inst_keep = KeepVal::new(inst);
        make_fn(mname, move |cargs, ckw| fa(inst_keep.val(), cargs, ckw))
    });
    let d_dict = py_dict_val(vec![(py_str_val("__get__"), get_fn)]);
    let d_cls = pyc_rt::object_model::build_class("_WebDataMethodDesc", &[obj_cls], d_dict, &[]);
    pyc_rt::object_model::object_new(d_cls)
}

// =========================================================================
// Shared CSPRNG (`/dev/urandom`) & Constant-Time Compare
// =========================================================================

fn urandom_bytes(n: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; n];
    if n == 0 {
        return Ok(buf);
    }
    let mut f = std::fs::File::open("/dev/urandom")
        .map_err(|e| format!("failed to open /dev/urandom: {e}"))?;
    f.read_exact(&mut buf)
        .map_err(|e| format!("failed to read /dev/urandom: {e}"))?;
    Ok(buf)
}

fn ct_compare_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn py_compare_digest(args: &[PyVal]) -> PyVal {
    if args.len() < 2 {
        return raise_exc("TypeError", "compare_digest() takes exactly 2 arguments");
    }
    if let (Some(a), Some(b)) = (as_bytes_exact(args[0]), as_bytes_exact(args[1])) {
        return PyVal::from_bool(ct_compare_bytes(&a, &b));
    }
    if let (Some(a), Some(b)) = (as_str_exact(args[0]), as_str_exact(args[1])) {
        if !a.is_ascii() || !b.is_ascii() {
            return raise_exc(
                "TypeError",
                "comparing strings with non-ASCII characters is not supported",
            );
        }
        return PyVal::from_bool(ct_compare_bytes(a.as_bytes(), b.as_bytes()));
    }
    raise_exc(
        "TypeError",
        "unsupported operand types(s) or combination of types for compare_digest",
    )
}

fn bytes_to_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(data.len() * 2);
    for &b in data {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

// =========================================================================
// `secrets` Module
// =========================================================================

fn csprng_u64() -> Result<u64, String> {
    let b = urandom_bytes(8)?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&b);
    Ok(u64::from_be_bytes(arr))
}

fn csprng_randbits(k: usize) -> Result<BigInt, String> {
    if k == 0 {
        return Ok(BigInt::from(0));
    }
    let nbytes = k.div_ceil(8);
    let mut bytes = urandom_bytes(nbytes)?;
    let excess = nbytes * 8 - k;
    if excess > 0 {
        bytes[0] &= (1u8 << (8 - excess)) - 1;
    }
    Ok(BigInt::from_bytes_be(num_bigint::Sign::Plus, &bytes))
}

fn csprng_randbelow(bound: &BigInt) -> Result<BigInt, String> {
    if *bound <= BigInt::from(0) {
        return Err("Upper bound must be positive.".to_owned());
    }
    if *bound == BigInt::from(1) {
        return Ok(BigInt::from(0));
    }
    let bits = bound.bits() as usize;
    loop {
        let r = csprng_randbits(bits)?;
        if r < *bound {
            return Ok(r);
        }
    }
}

pub(crate) fn build_secrets_module() -> PyVal {
    let token_bytes = make_fn("token_bytes", |args, kw| {
        let n = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "nbytes"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) })
            .unwrap_or(32);
        if n < 0 {
            return raise_exc("ValueError", "nbytes must be non-negative");
        }
        match urandom_bytes(n as usize) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("OSError", e),
        }
    });

    let token_hex = make_fn("token_hex", |args, kw| {
        let n = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "nbytes"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) })
            .unwrap_or(32);
        if n < 0 {
            return raise_exc("ValueError", "nbytes must be non-negative");
        }
        match urandom_bytes(n as usize) {
            Ok(b) => py_str_val(bytes_to_hex(&b)),
            Err(e) => raise_exc("OSError", e),
        }
    });

    let token_urlsafe = make_fn("token_urlsafe", |args, kw| {
        let n = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "nbytes"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) })
            .unwrap_or(32);
        if n < 0 {
            return raise_exc("ValueError", "nbytes must be non-negative");
        }
        match urandom_bytes(n as usize) {
            Ok(b) => {
                let raw = b64_enc(&b, B64_URL);
                let s = String::from_utf8_lossy(&raw);
                py_str_val(s.trim_end_matches('=').to_owned())
            }
            Err(e) => raise_exc("OSError", e),
        }
    });

    let randbits_fn = make_fn("randbits", |args, _| {
        let Some(k) = args.first().and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "randbits() requires an integer argument");
        };
        if k < 0 {
            return raise_exc("ValueError", "number of bits must be non-negative");
        }
        match csprng_randbits(k as usize) {
            Ok(bi) => make_bigint(bi),
            Err(e) => raise_exc("OSError", e),
        }
    });

    let randbelow_fn = make_fn("randbelow", |args, _| {
        let Some(bound) = args.first().and_then(|&v| as_bigint(v)) else {
            return raise_exc("TypeError", "randbelow() requires an integer argument");
        };
        match csprng_randbelow(&bound) {
            Ok(r) => make_bigint(r),
            Err(e) => raise_exc("ValueError", e),
        }
    });

    let choice_fn = make_fn("choice", |args, _| {
        let Some(&seq) = args.first() else {
            return raise_exc("TypeError", "choice() requires a sequence");
        };
        let items = collect_seq(seq);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        if items.is_empty() {
            return raise_exc("IndexError", "Cannot choose from an empty sequence");
        }
        let bound = BigInt::from(items.len());
        match csprng_randbelow(&bound) {
            Ok(idx) => items[idx.to_usize().unwrap_or(0)],
            Err(e) => raise_exc("OSError", e),
        }
    });

    let sys_rand = make_fn("SystemRandom", |_, _| {
        make_native_obj(
            "SystemRandom",
            vec![
                (
                    "getrandbits".to_owned(),
                    make_fn("getrandbits", |args, _| {
                        let k = args.first().and_then(|&v| as_i64(v)).unwrap_or(0).max(0) as usize;
                        match csprng_randbits(k) {
                            Ok(bi) => make_bigint(bi),
                            Err(e) => raise_exc("OSError", e),
                        }
                    }),
                ),
                (
                    "randrange".to_owned(),
                    make_fn("randrange", |args, _| {
                        let (start, stop) = match args.len() {
                            1 => (0i64, as_i64(args[0]).unwrap_or(1)),
                            _ => (as_i64(args[0]).unwrap_or(0), as_i64(args[1]).unwrap_or(1)),
                        };
                        if stop <= start {
                            return raise_exc("ValueError", "empty range for randrange()");
                        }
                        let span = BigInt::from(stop - start);
                        match csprng_randbelow(&span) {
                            Ok(r) => py_int_val(start + r.to_i64().unwrap_or(0)),
                            Err(e) => raise_exc("OSError", e),
                        }
                    }),
                ),
                (
                    "randint".to_owned(),
                    make_fn("randint", |args, _| {
                        let a = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
                        let b = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(0);
                        if b < a {
                            return raise_exc("ValueError", "empty range for randint()");
                        }
                        let span = BigInt::from(b - a + 1);
                        match csprng_randbelow(&span) {
                            Ok(r) => py_int_val(a + r.to_i64().unwrap_or(0)),
                            Err(e) => raise_exc("OSError", e),
                        }
                    }),
                ),
                (
                    "random".to_owned(),
                    make_fn("random", |_, _| {
                        let v = csprng_u64().unwrap_or(0) >> 11;
                        PyVal::from_float((v as f64) * (1.0 / ((1u64 << 53) as f64)))
                    }),
                ),
            ],
        )
    });

    make_module(
        "secrets",
        vec![
            ("DEFAULT_ENTROPY".to_owned(), py_int_val(32)),
            ("token_bytes".to_owned(), token_bytes),
            ("token_hex".to_owned(), token_hex),
            ("token_urlsafe".to_owned(), token_urlsafe),
            ("randbits".to_owned(), randbits_fn),
            ("randbelow".to_owned(), randbelow_fn),
            ("choice".to_owned(), choice_fn),
            (
                "compare_digest".to_owned(),
                make_fn("compare_digest", |args, _| py_compare_digest(args)),
            ),
            ("SystemRandom".to_owned(), sys_rand),
        ],
    )
}

// =========================================================================
// `hmac` Module (RFC 2104)
// =========================================================================

fn resolve_digest_name(v: PyVal) -> Result<String, String> {
    if v.is_none() {
        return Err("Missing required argument 'digestmod'.".to_owned());
    }
    if let Some(s) = as_str_exact(v) {
        return Ok(s.to_ascii_lowercase().replace('-', ""));
    }
    let name_v = ops::py_getattr(v, "__name__");
    if !ops::has_exc() {
        let raw = fmt::py_str(name_v).to_ascii_lowercase();
        let trimmed = raw
            .strip_prefix("openssl_")
            .unwrap_or(&raw)
            .replace('-', "");
        return Ok(trimmed);
    }
    ops::clear_exc();
    // Try calling digestmod() and reading .name
    let inst = ops::call_value(v, &[], &[]);
    if !ops::has_exc() {
        let nv = ops::py_getattr(inst, "name");
        if !ops::has_exc() {
            return Ok(fmt::py_str(nv).to_ascii_lowercase().replace('-', ""));
        }
        ops::clear_exc();
    } else {
        ops::clear_exc();
    }
    Err("unsupported digestmod".to_owned())
}

fn compute_hmac_bytes(
    key: &[u8],
    msg: &[u8],
    algo: &str,
) -> Result<(Vec<u8>, usize, usize), String> {
    let (sample, block_size) =
        compute_hash_bytes(algo, &[]).ok_or_else(|| format!("unsupported hash type {algo}"))?;
    let digest_size = sample.len();

    let mut k_block = if key.len() > block_size {
        compute_hash_bytes(algo, key)
            .map(|(h, _)| h)
            .unwrap_or_default()
    } else {
        key.to_vec()
    };
    k_block.resize(block_size, 0u8);

    let mut ipad = Vec::with_capacity(block_size + msg.len());
    let mut opad = Vec::with_capacity(block_size + digest_size);
    for &b in &k_block {
        ipad.push(b ^ 0x36);
        opad.push(b ^ 0x5c);
    }
    ipad.extend_from_slice(msg);
    let inner = compute_hash_bytes(algo, &ipad)
        .map(|(h, _)| h)
        .ok_or_else(|| format!("unsupported hash type {algo}"))?;
    opad.extend_from_slice(&inner);
    let outer = compute_hash_bytes(algo, &opad)
        .map(|(h, _)| h)
        .ok_or_else(|| format!("unsupported hash type {algo}"))?;
    Ok((outer, digest_size, block_size))
}

struct HmacState {
    key: Vec<u8>,
    algo: String,
    buf: Vec<u8>,
}

fn make_hmac_obj(key: Vec<u8>, msg: Vec<u8>, algo: String) -> PyVal {
    let (sample, block_size) = match compute_hash_bytes(&algo, &[]) {
        Some(v) => v,
        None => return raise_exc("ValueError", format!("unsupported hash type {algo}")),
    };
    let digest_size = sample.len();
    let state = Arc::new(Mutex::new(HmacState {
        key,
        algo: algo.clone(),
        buf: msg,
    }));

    let s1 = Arc::clone(&state);
    let update_fn = make_fn("update", move |args, _| {
        let Some(&dv) = args.first() else {
            return raise_exc("TypeError", "update() requires a bytes argument");
        };
        let Some(bs) = as_bytes_exact(dv) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        if let Ok(mut st) = s1.lock() {
            st.buf.extend_from_slice(&bs);
        }
        PyVal::NONE
    });

    let s2 = Arc::clone(&state);
    let digest_fn = make_fn("digest", move |_, _| {
        let Ok(st) = s2.lock() else {
            return py_bytes_val(Vec::new());
        };
        match compute_hmac_bytes(&st.key, &st.buf, &st.algo) {
            Ok((d, _, _)) => py_bytes_val(d),
            Err(e) => raise_exc("ValueError", e),
        }
    });

    let s3 = Arc::clone(&state);
    let hexdigest_fn = make_fn("hexdigest", move |_, _| {
        let Ok(st) = s3.lock() else {
            return py_str_val("");
        };
        match compute_hmac_bytes(&st.key, &st.buf, &st.algo) {
            Ok((d, _, _)) => py_str_val(bytes_to_hex(&d)),
            Err(e) => raise_exc("ValueError", e),
        }
    });

    let s4 = Arc::clone(&state);
    let copy_fn = make_fn("copy", move |_, _| {
        let Ok(st) = s4.lock() else {
            return PyVal::NONE;
        };
        make_hmac_obj(st.key.clone(), st.buf.clone(), st.algo.clone())
    });

    let name_str = format!("hmac-{algo}");
    make_native_obj(
        "HMAC",
        vec![
            ("name".to_owned(), py_str_val(name_str)),
            ("digest_size".to_owned(), py_int_val(digest_size as i64)),
            ("block_size".to_owned(), py_int_val(block_size as i64)),
            ("update".to_owned(), update_fn),
            ("digest".to_owned(), digest_fn),
            ("hexdigest".to_owned(), hexdigest_fn),
            ("copy".to_owned(), copy_fn),
        ],
    )
}

fn hmac_ctor(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let Some(key) = args
        .first()
        .copied()
        .or_else(|| kw_get(kw, "key"))
        .and_then(as_bytes_exact)
    else {
        return raise_exc("TypeError", "key: expected bytes or bytearray");
    };
    let msg_v = args
        .get(1)
        .copied()
        .or_else(|| kw_get(kw, "msg"))
        .unwrap_or(PyVal::NONE);
    let msg = if msg_v.is_none() {
        Vec::new()
    } else if let Some(b) = as_bytes_exact(msg_v) {
        b
    } else {
        return raise_exc("TypeError", "msg: expected bytes or bytearray");
    };
    let digestmod_v = args
        .get(2)
        .copied()
        .or_else(|| kw_get(kw, "digestmod"))
        .unwrap_or(PyVal::NONE);
    let algo = match resolve_digest_name(digestmod_v) {
        Ok(a) => a,
        Err(e) => return raise_exc("TypeError", e),
    };
    make_hmac_obj(key, msg, algo)
}

pub(crate) fn build_hmac_module() -> PyVal {
    let digest_fn = make_fn("digest", |args, kw| {
        let Some(key) = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "key"))
            .and_then(as_bytes_exact)
        else {
            return raise_exc("TypeError", "key must be bytes");
        };
        let Some(msg) = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "msg"))
            .and_then(as_bytes_exact)
        else {
            return raise_exc("TypeError", "msg must be bytes");
        };
        let dm = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "digest"))
            .unwrap_or(PyVal::NONE);
        let algo = match resolve_digest_name(dm) {
            Ok(a) => a,
            Err(e) => return raise_exc("TypeError", e),
        };
        match compute_hmac_bytes(&key, &msg, &algo) {
            Ok((d, _, _)) => py_bytes_val(d),
            Err(e) => raise_exc("ValueError", e),
        }
    });

    make_module(
        "hmac",
        vec![
            ("HMAC".to_owned(), make_fn("HMAC", hmac_ctor)),
            ("new".to_owned(), make_fn("new", hmac_ctor)),
            ("digest".to_owned(), digest_fn),
            (
                "compare_digest".to_owned(),
                make_fn("compare_digest", |args, _| py_compare_digest(args)),
            ),
        ],
    )
}

// =========================================================================
// `uuid` Module (RFC 4122 + RFC 9562 UUIDv6/UUIDv7)
// =========================================================================

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
struct UuidData([u8; 16]);

impl UuidData {
    fn from_u128(n: u128) -> Self {
        Self(n.to_be_bytes())
    }

    fn as_u128(self) -> u128 {
        u128::from_be_bytes(self.0)
    }

    fn parse_hex(raw: &str) -> Result<Self, String> {
        let mut s = raw.trim();
        if let Some(rest) = s.strip_prefix("urn:") {
            s = rest;
        }
        if let Some(rest) = s.strip_prefix("uuid:") {
            s = rest;
        }
        s = s.trim_start_matches('{').trim_end_matches('}');
        let cleaned: String = s.chars().filter(|&c| c != '-').collect();
        if cleaned.len() != 32 {
            return Err("badly formed hexadecimal UUID string".to_owned());
        }
        let mut out = [0u8; 16];
        for i in 0..16 {
            let byte = u8::from_str_radix(&cleaned[i * 2..i * 2 + 2], 16)
                .map_err(|_| "badly formed hexadecimal UUID string".to_owned())?;
            out[i] = byte;
        }
        Ok(Self(out))
    }

    fn to_canonical_string(self) -> String {
        let h = bytes_to_hex(&self.0);
        format!(
            "{}-{}-{}-{}-{}",
            &h[0..8],
            &h[8..12],
            &h[12..16],
            &h[16..20],
            &h[20..32]
        )
    }

    fn bytes_le(self) -> [u8; 16] {
        let b = self.0;
        [
            b[3], b[2], b[1], b[0], b[5], b[4], b[7], b[6], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15],
        ]
    }

    fn variant_str(self) -> &'static str {
        let v = self.0[8];
        if (v & 0x80) == 0 {
            "reserved for NCS compatibility"
        } else if (v & 0xc0) == 0x80 {
            "specified in RFC 4122"
        } else if (v & 0xe0) == 0xc0 {
            "reserved for Microsoft compatibility"
        } else {
            "reserved for future definition"
        }
    }

    fn version(self) -> Option<i64> {
        if (self.0[8] & 0xc0) == 0x80 {
            Some(i64::from((self.0[6] >> 4) & 0x0f))
        } else {
            None
        }
    }

    fn fields(self) -> (u32, u16, u16, u8, u8, u64) {
        let b = self.0;
        let time_low = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        let time_mid = u16::from_be_bytes([b[4], b[5]]);
        let time_hi_ver = u16::from_be_bytes([b[6], b[7]]);
        let clock_hi = b[8];
        let clock_lo = b[9];
        let node = u64::from_be_bytes([0, 0, b[10], b[11], b[12], b[13], b[14], b[15]]);
        (time_low, time_mid, time_hi_ver, clock_hi, clock_lo, node)
    }

    fn apply_version(mut self, ver: u8) -> Self {
        self.0[6] = (self.0[6] & 0x0f) | ((ver & 0x0f) << 4);
        self.0[8] = (self.0[8] & 0x3f) | 0x80;
        self
    }
}

fn make_uuid_obj(u: UuidData) -> PyVal {
    let canon = u.to_canonical_string();
    let hex = bytes_to_hex(&u.0);
    let urn = format!("urn:uuid:{canon}");
    let repr_s = format!("UUID('{canon}')");
    let (tl, tm, thv, ch, cl, node) = u.fields();
    let time_val: u64 = ((u64::from(thv & 0x0fff)) << 48) | (u64::from(tm) << 32) | u64::from(tl);
    let int_val = make_bigint(BigInt::from(u.as_u128()));
    let fields_tup = py_tuple_val(vec![
        py_int_val(i64::from(tl)),
        py_int_val(i64::from(tm)),
        py_int_val(i64::from(thv)),
        py_int_val(i64::from(ch)),
        py_int_val(i64::from(cl)),
        py_int_val(node as i64),
    ]);
    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(&other) = args.first() else {
            return PyVal::FALSE;
        };
        if let Some(ou) = extract_payload::<UuidData>(other) {
            return PyVal::from_bool(u == *ou);
        }
        PyVal::FALSE
    });
    let lt_fn = make_fn("__lt__", move |args, _| {
        let Some(&other) = args.first() else {
            return PyVal::FALSE;
        };
        if let Some(ou) = extract_payload::<UuidData>(other) {
            return PyVal::from_bool(u < *ou);
        }
        raise_exc("TypeError", "'<' not supported between instances")
    });
    let le_fn = make_fn("__le__", move |args, _| {
        let Some(&other) = args.first() else {
            return PyVal::FALSE;
        };
        if let Some(ou) = extract_payload::<UuidData>(other) {
            return PyVal::from_bool(u <= *ou);
        }
        raise_exc("TypeError", "'<=' not supported between instances")
    });
    let gt_fn = make_fn("__gt__", move |args, _| {
        let Some(&other) = args.first() else {
            return PyVal::FALSE;
        };
        if let Some(ou) = extract_payload::<UuidData>(other) {
            return PyVal::from_bool(u > *ou);
        }
        raise_exc("TypeError", "'>' not supported between instances")
    });
    let ge_fn = make_fn("__ge__", move |args, _| {
        let Some(&other) = args.first() else {
            return PyVal::FALSE;
        };
        if let Some(ou) = extract_payload::<UuidData>(other) {
            return PyVal::from_bool(u >= *ou);
        }
        raise_exc("TypeError", "'>=' not supported between instances")
    });
    let hash_v = (u.as_u128() ^ (u.as_u128() >> 64)) as i64;
    let canon_c = canon.clone();
    make_native_obj_with(
        "UUID",
        vec![
            ("hex".to_owned(), py_str_val(hex)),
            ("urn".to_owned(), py_str_val(urn)),
            ("bytes".to_owned(), py_bytes_val(u.0.to_vec())),
            ("bytes_le".to_owned(), py_bytes_val(u.bytes_le().to_vec())),
            ("fields".to_owned(), fields_tup),
            ("int".to_owned(), int_val),
            ("time".to_owned(), py_int_val(time_val as i64)),
            ("node".to_owned(), py_int_val(node as i64)),
            ("variant".to_owned(), py_str_val(u.variant_str())),
            (
                "version".to_owned(),
                u.version().map_or(PyVal::NONE, py_int_val),
            ),
            (
                "__str__".to_owned(),
                make_fn("__str__", move |_, _| py_str_val(canon_c.clone())),
            ),
            (
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| py_str_val(repr_s.clone())),
            ),
            (
                "__int__".to_owned(),
                make_fn("__int__", move |_, _| {
                    make_bigint(BigInt::from(u.as_u128()))
                }),
            ),
            (
                "__hash__".to_owned(),
                make_fn("__hash__", move |_, _| py_int_val(hash_v)),
            ),
            ("__eq__".to_owned(), eq_fn),
            ("__lt__".to_owned(), lt_fn),
            ("__le__".to_owned(), le_fn),
            ("__gt__".to_owned(), gt_fn),
            ("__ge__".to_owned(), ge_fn),
        ],
        u,
    )
}

fn uuid_ctor(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let hex_arg = args.first().copied().or_else(|| kw_get(kw, "hex"));
    let bytes_arg = kw_get(kw, "bytes").or_else(|| args.get(1).copied());
    let bytes_le_arg = kw_get(kw, "bytes_le").or_else(|| args.get(2).copied());
    let fields_arg = kw_get(kw, "fields").or_else(|| args.get(3).copied());
    let int_arg = kw_get(kw, "int").or_else(|| args.get(4).copied());
    let version_arg = kw_get(kw, "version").or_else(|| args.get(5).copied());

    let mut data = if let Some(hv) = hex_arg
        && !hv.is_none()
    {
        match UuidData::parse_hex(&fmt::py_str(hv)) {
            Ok(d) => d,
            Err(e) => return raise_exc("ValueError", e),
        }
    } else if let Some(bv) = bytes_arg
        && !bv.is_none()
    {
        let Some(bs) = as_bytes_exact(bv) else {
            return raise_exc("TypeError", "bytes must be a 16-byte bytes object");
        };
        if bs.len() != 16 {
            return raise_exc("ValueError", "bytes is not a 16-char string");
        }
        let mut arr = [0u8; 16];
        arr.copy_from_slice(&bs);
        UuidData(arr)
    } else if let Some(blv) = bytes_le_arg
        && !blv.is_none()
    {
        let Some(bs) = as_bytes_exact(blv) else {
            return raise_exc("TypeError", "bytes_le must be a 16-byte bytes object");
        };
        if bs.len() != 16 {
            return raise_exc("ValueError", "bytes_le is not a 16-char string");
        }
        let arr = [
            bs[3], bs[2], bs[1], bs[0], bs[5], bs[4], bs[7], bs[6], bs[8], bs[9], bs[10], bs[11],
            bs[12], bs[13], bs[14], bs[15],
        ];
        UuidData(arr)
    } else if let Some(fv) = fields_arg
        && !fv.is_none()
    {
        let fs = collect_seq(fv);
        if fs.len() != 6 {
            return raise_exc("ValueError", "fields is not a 6-tuple");
        }
        let tl = as_i64(fs[0]).unwrap_or(0) as u32;
        let tm = as_i64(fs[1]).unwrap_or(0) as u16;
        let th = as_i64(fs[2]).unwrap_or(0) as u16;
        let ch = as_i64(fs[3]).unwrap_or(0) as u8;
        let cl = as_i64(fs[4]).unwrap_or(0) as u8;
        let node = as_i64(fs[5]).unwrap_or(0) as u64;
        let mut arr = [0u8; 16];
        arr[0..4].copy_from_slice(&tl.to_be_bytes());
        arr[4..6].copy_from_slice(&tm.to_be_bytes());
        arr[6..8].copy_from_slice(&th.to_be_bytes());
        arr[8] = ch;
        arr[9] = cl;
        arr[10..16].copy_from_slice(&node.to_be_bytes()[2..8]);
        UuidData(arr)
    } else if let Some(iv) = int_arg
        && !iv.is_none()
    {
        let Some(bi) = as_bigint(iv) else {
            return raise_exc("TypeError", "int must be an integer");
        };
        let Some(n) = bi.to_u128() else {
            return raise_exc("ValueError", "int is out of range (need a 128-bit value)");
        };
        UuidData::from_u128(n)
    } else {
        return raise_exc(
            "TypeError",
            "one of the hex, bytes, bytes_le, fields, or int arguments must be given",
        );
    };

    if let Some(vv) = version_arg
        && !vv.is_none()
        && let Some(ver) = as_i64(vv)
    {
        if !(1..=8).contains(&ver) {
            return raise_exc("ValueError", "illegal version number");
        }
        data = data.apply_version(ver as u8);
    }
    make_uuid_obj(data)
}

pub(crate) fn build_uuid_module() -> PyVal {
    let ns_dns = UuidData([
        0x6b, 0xa7, 0xb8, 0x10, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30,
        0xc8,
    ]);
    let ns_url = UuidData([
        0x6b, 0xa7, 0xb8, 0x11, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30,
        0xc8,
    ]);
    let ns_oid = UuidData([
        0x6b, 0xa7, 0xb8, 0x12, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30,
        0xc8,
    ]);
    let ns_x500 = UuidData([
        0x6b, 0xa7, 0xb8, 0x14, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30,
        0xc8,
    ]);

    let uuid4_fn = make_fn("uuid4", |_, _| {
        let b = match urandom_bytes(16) {
            Ok(v) => v,
            Err(e) => return raise_exc("OSError", e),
        };
        let mut arr = [0u8; 16];
        arr.copy_from_slice(&b);
        make_uuid_obj(UuidData(arr).apply_version(4))
    });

    let uuid3_fn = make_fn("uuid3", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "uuid3() requires (namespace, name)");
        }
        let Some(ns) = extract_payload::<UuidData>(args[0]) else {
            return raise_exc("TypeError", "namespace must be a UUID");
        };
        let name_bytes =
            as_bytes_exact(args[1]).unwrap_or_else(|| fmt::py_str(args[1]).into_bytes());
        let mut inp = Vec::with_capacity(16 + name_bytes.len());
        inp.extend_from_slice(&ns.0);
        inp.extend_from_slice(&name_bytes);
        let h = md5_bytes(&inp);
        let mut arr = [0u8; 16];
        arr.copy_from_slice(&h[..16]);
        make_uuid_obj(UuidData(arr).apply_version(3))
    });

    let uuid5_fn = make_fn("uuid5", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "uuid5() requires (namespace, name)");
        }
        let Some(ns) = extract_payload::<UuidData>(args[0]) else {
            return raise_exc("TypeError", "namespace must be a UUID");
        };
        let name_bytes =
            as_bytes_exact(args[1]).unwrap_or_else(|| fmt::py_str(args[1]).into_bytes());
        let mut inp = Vec::with_capacity(16 + name_bytes.len());
        inp.extend_from_slice(&ns.0);
        inp.extend_from_slice(&name_bytes);
        let h = sha1_bytes(&inp);
        let mut arr = [0u8; 16];
        arr.copy_from_slice(&h[..16]);
        make_uuid_obj(UuidData(arr).apply_version(5))
    });

    let uuid1_fn = make_fn("uuid1", |args, kw| {
        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let ts_100ns = (now_ns / 100) as u64 + 0x01b2_1dd2_1381_4000u64;
        let rnd = urandom_bytes(8).unwrap_or_else(|_| vec![0u8; 8]);
        let node = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "node"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) })
            .map_or_else(
                || {
                    u64::from_be_bytes([
                        0,
                        0,
                        rnd[0] | 0x01,
                        rnd[1],
                        rnd[2],
                        rnd[3],
                        rnd[4],
                        rnd[5],
                    ])
                },
                |n| n as u64,
            );
        let cseq = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "clock_seq"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) })
            .map_or_else(
                || u16::from_be_bytes([rnd[6], rnd[7]]) & 0x3fff,
                |c| (c as u16) & 0x3fff,
            );
        let tl = (ts_100ns & 0xffff_ffff) as u32;
        let tm = ((ts_100ns >> 32) & 0xffff) as u16;
        let th = (((ts_100ns >> 48) & 0x0fff) as u16) | 0x1000;
        let mut arr = [0u8; 16];
        arr[0..4].copy_from_slice(&tl.to_be_bytes());
        arr[4..6].copy_from_slice(&tm.to_be_bytes());
        arr[6..8].copy_from_slice(&th.to_be_bytes());
        arr[8] = ((cseq >> 8) as u8 & 0x3f) | 0x80;
        arr[9] = (cseq & 0xff) as u8;
        arr[10..16].copy_from_slice(&node.to_be_bytes()[2..8]);
        make_uuid_obj(UuidData(arr))
    });

    let uuid6_fn = make_fn("uuid6", |_, _| {
        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let ts = (now_ns / 100) as u64 + 0x01b2_1dd2_1381_4000u64;
        let rnd = urandom_bytes(8).unwrap_or_else(|_| vec![0u8; 8]);
        let mut arr = [0u8; 16];
        let th = ((ts >> 28) & 0xffff_ffff) as u32;
        let tm = ((ts >> 12) & 0xffff) as u16;
        let tl = ((ts & 0x0fff) as u16) | 0x6000;
        arr[0..4].copy_from_slice(&th.to_be_bytes());
        arr[4..6].copy_from_slice(&tm.to_be_bytes());
        arr[6..8].copy_from_slice(&tl.to_be_bytes());
        arr[8] = (rnd[0] & 0x3f) | 0x80;
        arr[9..16].copy_from_slice(&rnd[1..8]);
        make_uuid_obj(UuidData(arr))
    });

    let uuid7_fn = make_fn("uuid7", |_, _| {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u64, |d| d.as_millis() as u64);
        let rnd = urandom_bytes(10).unwrap_or_else(|_| vec![0u8; 10]);
        let mut arr = [0u8; 16];
        arr[0..6].copy_from_slice(&now_ms.to_be_bytes()[2..8]);
        arr[6..16].copy_from_slice(&rnd[0..10]);
        make_uuid_obj(UuidData(arr).apply_version(7))
    });

    make_module(
        "uuid",
        vec![
            ("UUID".to_owned(), make_fn("UUID", uuid_ctor)),
            ("uuid1".to_owned(), uuid1_fn),
            ("uuid3".to_owned(), uuid3_fn),
            ("uuid4".to_owned(), uuid4_fn),
            ("uuid5".to_owned(), uuid5_fn),
            ("uuid6".to_owned(), uuid6_fn),
            ("uuid7".to_owned(), uuid7_fn),
            ("NAMESPACE_DNS".to_owned(), make_uuid_obj(ns_dns)),
            ("NAMESPACE_URL".to_owned(), make_uuid_obj(ns_url)),
            ("NAMESPACE_OID".to_owned(), make_uuid_obj(ns_oid)),
            ("NAMESPACE_X500".to_owned(), make_uuid_obj(ns_x500)),
            ("NIL".to_owned(), make_uuid_obj(UuidData([0u8; 16]))),
            ("MAX".to_owned(), make_uuid_obj(UuidData([0xffu8; 16]))),
            ("RFC_4122".to_owned(), py_str_val("specified in RFC 4122")),
            (
                "RESERVED_NCS".to_owned(),
                py_str_val("reserved for NCS compatibility"),
            ),
            (
                "RESERVED_MICROSOFT".to_owned(),
                py_str_val("reserved for Microsoft compatibility"),
            ),
            (
                "RESERVED_FUTURE".to_owned(),
                py_str_val("reserved for future definition"),
            ),
        ],
    )
}

// =========================================================================
// `ipaddress` Module (IPv4 / IPv6 Addresses, Networks, Interfaces)
// =========================================================================

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum IpAddrVal {
    V4(u32),
    V6(u128),
}

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum IpNetVal {
    V4 { net: u32, prefix: u8 },
    V6 { net: u128, prefix: u8 },
}

fn parse_ipv4(s: &str) -> Result<u32, String> {
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() != 4 {
        return Err(format!("Expected 4 octets in '{s}'"));
    }
    let mut out = 0u32;
    for p in parts {
        if p.is_empty()
            || (p.len() > 1 && p.starts_with('0'))
            || !p.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(format!("Invalid octet '{p}' in '{s}'"));
        }
        let val = p
            .parse::<u16>()
            .map_err(|_| format!("Invalid octet '{p}' in '{s}'"))?;
        if val > 255 {
            return Err(format!("Octet {val} (> 255) not permitted in '{s}'"));
        }
        out = (out << 8) | u32::from(val);
    }
    Ok(out)
}

fn format_ipv4(v: u32) -> String {
    let b = v.to_be_bytes();
    format!("{}.{}.{}.{}", b[0], b[1], b[2], b[3])
}

fn parse_ipv6(s: &str) -> Result<u128, String> {
    let core = s.split('%').next().unwrap_or(s);
    if core.is_empty() {
        return Err("Address cannot be empty".to_owned());
    }
    let parts: Vec<&str> = core.split("::").collect();
    if parts.len() > 2 {
        return Err(format!("At most one '::' permitted in '{s}'"));
    }
    let parse_side = |side: &str| -> Result<Vec<u16>, String> {
        if side.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let segs: Vec<&str> = side.split(':').collect();
        for (i, seg) in segs.iter().enumerate() {
            if seg.contains('.') && i + 1 == segs.len() {
                let v4 = parse_ipv4(seg)?;
                out.push((v4 >> 16) as u16);
                out.push((v4 & 0xffff) as u16);
            } else {
                if seg.is_empty() || seg.len() > 4 {
                    return Err(format!("Invalid hextet '{seg}' in '{s}'"));
                }
                let h = u16::from_str_radix(seg, 16)
                    .map_err(|_| format!("Invalid hextet '{seg}' in '{s}'"))?;
                out.push(h);
            }
        }
        Ok(out)
    };
    let groups = if parts.len() == 2 {
        let left = parse_side(parts[0])?;
        let right = parse_side(parts[1])?;
        if left.len() + right.len() >= 8 {
            return Err(format!("Expected at most 7 other parts with '::' in '{s}'"));
        }
        let mut full = Vec::with_capacity(8);
        full.extend_from_slice(&left);
        full.resize(8 - right.len(), 0);
        full.extend_from_slice(&right);
        full
    } else {
        let full = parse_side(parts[0])?;
        if full.len() != 8 {
            return Err(format!("Expected 8 hextets in '{s}'"));
        }
        full
    };
    let mut val = 0u128;
    for g in groups {
        val = (val << 16) | u128::from(g);
    }
    Ok(val)
}

fn format_ipv6_compressed(v: u128) -> String {
    let mut hextets = [0u16; 8];
    for (i, slot) in hextets.iter_mut().enumerate() {
        *slot = ((v >> (112 - i * 16)) & 0xffff) as u16;
    }
    // Find longest run of >= 2 consecutive zeros (RFC 5952).
    let (mut best_start, mut best_len) = (0usize, 0usize);
    let mut i = 0;
    while i < 8 {
        if hextets[i] == 0 {
            let start = i;
            while i < 8 && hextets[i] == 0 {
                i += 1;
            }
            let len = i - start;
            if len > best_len && len >= 2 {
                best_start = start;
                best_len = len;
            }
        } else {
            i += 1;
        }
    }
    if best_len == 0 {
        return hextets
            .iter()
            .map(|h| format!("{h:x}"))
            .collect::<Vec<_>>()
            .join(":");
    }
    let left = hextets[..best_start]
        .iter()
        .map(|h| format!("{h:x}"))
        .collect::<Vec<_>>()
        .join(":");
    let right = hextets[best_start + best_len..]
        .iter()
        .map(|h| format!("{h:x}"))
        .collect::<Vec<_>>()
        .join(":");
    format!("{left}::{right}")
}

fn format_ipv6_exploded(v: u128) -> String {
    let mut parts = Vec::with_capacity(8);
    for i in 0..8 {
        let h = ((v >> (112 - i * 16)) & 0xffff) as u16;
        parts.push(format!("{h:04x}"));
    }
    parts.join(":")
}

fn ipv4_mask(prefix: u8) -> u32 {
    if prefix == 0 {
        0
    } else {
        !0u32 << (32 - prefix)
    }
}

fn ipv6_mask(prefix: u8) -> u128 {
    if prefix == 0 {
        0
    } else {
        !0u128 << (128 - prefix)
    }
}

fn ipv4_is_private(v: u32) -> bool {
    let b = v.to_be_bytes();
    b[0] == 10
        || (b[0] == 172 && (16..=31).contains(&b[1]))
        || (b[0] == 192 && b[1] == 168)
        || b[0] == 127
        || (b[0] == 169 && b[1] == 254)
        || v == 0
}

fn ipv6_is_private(v: u128) -> bool {
    let top16 = (v >> 112) as u16;
    v == 0 || v == 1 || (top16 & 0xfe00) == 0xfc00 || (top16 & 0xffc0) == 0xfe80
}

fn make_ip_addr_obj(addr: IpAddrVal) -> PyVal {
    let (
        type_name,
        ver,
        compressed,
        exploded,
        packed,
        is_priv,
        is_loop,
        is_mcast,
        is_ll,
        is_unspec,
    ) = match addr {
        IpAddrVal::V4(v) => {
            let s = format_ipv4(v);
            let b = v.to_be_bytes();
            (
                "IPv4Address",
                4i64,
                s.clone(),
                s,
                b.to_vec(),
                ipv4_is_private(v),
                b[0] == 127,
                (224..=239).contains(&b[0]),
                b[0] == 169 && b[1] == 254,
                v == 0,
            )
        }
        IpAddrVal::V6(v) => {
            let top16 = (v >> 112) as u16;
            (
                "IPv6Address",
                6i64,
                format_ipv6_compressed(v),
                format_ipv6_exploded(v),
                v.to_be_bytes().to_vec(),
                ipv6_is_private(v),
                v == 1,
                (v >> 120) == 0xff,
                (top16 & 0xffc0) == 0xfe80,
                v == 0,
            )
        }
    };
    let is_global = !is_priv && !is_mcast && !is_unspec;
    let repr_s = format!("{type_name}('{compressed}')");
    let str_s = compressed.clone();
    let int_bi = match addr {
        IpAddrVal::V4(v) => BigInt::from(v),
        IpAddrVal::V6(v) => BigInt::from(v),
    };
    let hash_v = match addr {
        IpAddrVal::V4(v) => i64::from(v),
        IpAddrVal::V6(v) => (v ^ (v >> 64)) as i64,
    };

    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(&o) = args.first() else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(extract_payload::<IpAddrVal>(o).is_some_and(|ov| *ov == addr))
    });
    let lt_fn = make_fn("__lt__", move |args, _| {
        let Some(&o) = args.first() else {
            return PyVal::FALSE;
        };
        match (addr, extract_payload::<IpAddrVal>(o).map(|x| *x)) {
            (IpAddrVal::V4(a), Some(IpAddrVal::V4(b))) => PyVal::from_bool(a < b),
            (IpAddrVal::V6(a), Some(IpAddrVal::V6(b))) => PyVal::from_bool(a < b),
            _ => raise_exc("TypeError", "cannot compare different IP address types"),
        }
    });
    let le_fn = make_fn("__le__", move |args, _| {
        let Some(&o) = args.first() else {
            return PyVal::FALSE;
        };
        match (addr, extract_payload::<IpAddrVal>(o).map(|x| *x)) {
            (IpAddrVal::V4(a), Some(IpAddrVal::V4(b))) => PyVal::from_bool(a <= b),
            (IpAddrVal::V6(a), Some(IpAddrVal::V6(b))) => PyVal::from_bool(a <= b),
            _ => raise_exc("TypeError", "cannot compare different IP address types"),
        }
    });
    let gt_fn = make_fn("__gt__", move |args, _| {
        let Some(&o) = args.first() else {
            return PyVal::FALSE;
        };
        match (addr, extract_payload::<IpAddrVal>(o).map(|x| *x)) {
            (IpAddrVal::V4(a), Some(IpAddrVal::V4(b))) => PyVal::from_bool(a > b),
            (IpAddrVal::V6(a), Some(IpAddrVal::V6(b))) => PyVal::from_bool(a > b),
            _ => raise_exc("TypeError", "cannot compare different IP address types"),
        }
    });
    let ge_fn = make_fn("__ge__", move |args, _| {
        let Some(&o) = args.first() else {
            return PyVal::FALSE;
        };
        match (addr, extract_payload::<IpAddrVal>(o).map(|x| *x)) {
            (IpAddrVal::V4(a), Some(IpAddrVal::V4(b))) => PyVal::from_bool(a >= b),
            (IpAddrVal::V6(a), Some(IpAddrVal::V6(b))) => PyVal::from_bool(a >= b),
            _ => raise_exc("TypeError", "cannot compare different IP address types"),
        }
    });
    let add_fn = make_fn("__add__", move |args, _| {
        let Some(delta) = args.first().and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "unsupported operand type(s) for +");
        };
        match addr {
            IpAddrVal::V4(v) => {
                let res = i64::from(v) + delta;
                if (0..=i64::from(u32::MAX)).contains(&res) {
                    make_ip_addr_obj(IpAddrVal::V4(res as u32))
                } else {
                    raise_exc("AddressValueError", "IPv4 address out of range")
                }
            }
            IpAddrVal::V6(v) => {
                let res = (v as i128).checked_add(i128::from(delta));
                match res {
                    Some(n) if n >= 0 => make_ip_addr_obj(IpAddrVal::V6(n as u128)),
                    _ => raise_exc("AddressValueError", "IPv6 address out of range"),
                }
            }
        }
    });
    let sub_fn = make_fn("__sub__", move |args, _| {
        let Some(delta) = args.first().and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "unsupported operand type(s) for -");
        };
        match addr {
            IpAddrVal::V4(v) => {
                let res = i64::from(v) - delta;
                if (0..=i64::from(u32::MAX)).contains(&res) {
                    make_ip_addr_obj(IpAddrVal::V4(res as u32))
                } else {
                    raise_exc("AddressValueError", "IPv4 address out of range")
                }
            }
            IpAddrVal::V6(v) => {
                let res = (v as i128).checked_sub(i128::from(delta));
                match res {
                    Some(n) if n >= 0 => make_ip_addr_obj(IpAddrVal::V6(n as u128)),
                    _ => raise_exc("AddressValueError", "IPv6 address out of range"),
                }
            }
        }
    });

    let int_bi_c = int_bi.clone();
    make_native_obj_with(
        type_name,
        vec![
            ("version".to_owned(), py_int_val(ver)),
            (
                "max_prefixlen".to_owned(),
                py_int_val(if ver == 4 { 32 } else { 128 }),
            ),
            ("compressed".to_owned(), py_str_val(compressed)),
            ("exploded".to_owned(), py_str_val(exploded)),
            ("packed".to_owned(), py_bytes_val(packed)),
            ("is_private".to_owned(), PyVal::from_bool(is_priv)),
            ("is_global".to_owned(), PyVal::from_bool(is_global)),
            ("is_loopback".to_owned(), PyVal::from_bool(is_loop)),
            ("is_multicast".to_owned(), PyVal::from_bool(is_mcast)),
            ("is_link_local".to_owned(), PyVal::from_bool(is_ll)),
            ("is_unspecified".to_owned(), PyVal::from_bool(is_unspec)),
            (
                "__str__".to_owned(),
                make_fn("__str__", move |_, _| py_str_val(str_s.clone())),
            ),
            (
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| py_str_val(repr_s.clone())),
            ),
            (
                "__int__".to_owned(),
                make_fn("__int__", move |_, _| make_bigint(int_bi_c.clone())),
            ),
            (
                "__hash__".to_owned(),
                make_fn("__hash__", move |_, _| py_int_val(hash_v)),
            ),
            ("__eq__".to_owned(), eq_fn),
            ("__lt__".to_owned(), lt_fn),
            ("__le__".to_owned(), le_fn),
            ("__gt__".to_owned(), gt_fn),
            ("__ge__".to_owned(), ge_fn),
            ("__add__".to_owned(), add_fn),
            ("__sub__".to_owned(), sub_fn),
        ],
        addr,
    )
}

fn net_contains(net: IpNetVal, addr: IpAddrVal) -> bool {
    match (net, addr) {
        (IpNetVal::V4 { net, prefix }, IpAddrVal::V4(ip)) => (ip & ipv4_mask(prefix)) == net,
        (IpNetVal::V6 { net, prefix }, IpAddrVal::V6(ip)) => (ip & ipv6_mask(prefix)) == net,
        _ => false,
    }
}

fn net_bounds(net: IpNetVal) -> (u128, u128, u8, u8) {
    match net {
        IpNetVal::V4 { net, prefix } => {
            let hostmask = !ipv4_mask(prefix);
            (u128::from(net), u128::from(net | hostmask), prefix, 32)
        }
        IpNetVal::V6 { net, prefix } => {
            let hostmask = !ipv6_mask(prefix);
            (net, net | hostmask, prefix, 128)
        }
    }
}

fn make_ip_net_obj(net: IpNetVal) -> PyVal {
    let (type_name, ver, prefix, net_addr, bcast_addr, mask_addr, hmask_addr, num_addrs, str_s) =
        match net {
            IpNetVal::V4 { net: n, prefix: p } => {
                let m = ipv4_mask(p);
                let hm = !m;
                let bc = n | hm;
                let count = BigInt::from(1u64) << (32 - p);
                let s = format!("{}/{p}", format_ipv4(n));
                (
                    "IPv4Network",
                    4i64,
                    p,
                    IpAddrVal::V4(n),
                    IpAddrVal::V4(bc),
                    IpAddrVal::V4(m),
                    IpAddrVal::V4(hm),
                    count,
                    s,
                )
            }
            IpNetVal::V6 { net: n, prefix: p } => {
                let m = ipv6_mask(p);
                let hm = !m;
                let bc = n | hm;
                let count = BigInt::from(1u64) << (128 - p);
                let s = format!("{}/{p}", format_ipv6_compressed(n));
                (
                    "IPv6Network",
                    6i64,
                    p,
                    IpAddrVal::V6(n),
                    IpAddrVal::V6(bc),
                    IpAddrVal::V6(m),
                    IpAddrVal::V6(hm),
                    count,
                    s,
                )
            }
        };

    let repr_s = format!("{type_name}('{str_s}')");
    let with_prefix = str_s.clone();
    let with_netmask = match (net_addr, mask_addr) {
        (IpAddrVal::V4(n), IpAddrVal::V4(m)) => format!("{}/{}", format_ipv4(n), format_ipv4(m)),
        (IpAddrVal::V6(n), IpAddrVal::V6(m)) => {
            format!(
                "{}/{}",
                format_ipv6_compressed(n),
                format_ipv6_compressed(m)
            )
        }
        _ => String::new(),
    };
    let with_hostmask = match (net_addr, hmask_addr) {
        (IpAddrVal::V4(n), IpAddrVal::V4(h)) => format!("{}/{}", format_ipv4(n), format_ipv4(h)),
        (IpAddrVal::V6(n), IpAddrVal::V6(h)) => {
            format!(
                "{}/{}",
                format_ipv6_compressed(n),
                format_ipv6_compressed(h)
            )
        }
        _ => String::new(),
    };

    let contains_fn = make_fn("__contains__", move |args, _| {
        let Some(&item) = args.first() else {
            return PyVal::FALSE;
        };
        if let Some(a) = extract_payload::<IpAddrVal>(item) {
            return PyVal::from_bool(net_contains(net, *a));
        }
        PyVal::FALSE
    });

    let hosts_fn = make_fn("hosts", move |_, _| {
        let (lo, hi, p, max_p) = net_bounds(net);
        let (start, end) = if p == max_p || p + 1 == max_p {
            (lo, hi)
        } else {
            (lo + 1, hi - 1)
        };
        let mut out = Vec::new();
        let mut cur = start;
        let limit = 65536usize;
        while cur <= end && out.len() < limit {
            let a = match net {
                IpNetVal::V4 { .. } => IpAddrVal::V4(cur as u32),
                IpNetVal::V6 { .. } => IpAddrVal::V6(cur),
            };
            out.push(make_ip_addr_obj(a));
            if cur == u128::MAX {
                break;
            }
            cur += 1;
        }
        ops::py_get_iter(py_list_val(out))
    });

    let iter_fn = make_fn("__iter__", move |_, _| {
        let (lo, hi, _, _) = net_bounds(net);
        let mut out = Vec::new();
        let mut cur = lo;
        let limit = 65536usize;
        while cur <= hi && out.len() < limit {
            let a = match net {
                IpNetVal::V4 { .. } => IpAddrVal::V4(cur as u32),
                IpNetVal::V6 { .. } => IpAddrVal::V6(cur),
            };
            out.push(make_ip_addr_obj(a));
            if cur == u128::MAX {
                break;
            }
            cur += 1;
        }
        ops::py_get_iter(py_list_val(out))
    });

    let subnets_fn = make_fn("subnets", move |args, kw| {
        let diff = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "prefixlen_diff"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) })
            .unwrap_or(1);
        let new_pref_opt = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "new_prefix"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) });
        let (lo, _, p, max_p) = net_bounds(net);
        let new_p = match new_pref_opt {
            Some(np) => {
                if np < i64::from(p) || np > i64::from(max_p) {
                    return raise_exc("ValueError", "new prefix must be longer");
                }
                np as u8
            }
            None => {
                if diff < 0 || i64::from(p) + diff > i64::from(max_p) {
                    return raise_exc("ValueError", "prefix length diff out of range");
                }
                (i64::from(p) + diff) as u8
            }
        };
        let count = 1u64 << (new_p - p);
        let step: u128 = 1u128 << (max_p - new_p);
        let mut out = Vec::new();
        for i in 0..count.min(65536) {
            let sub = match net {
                IpNetVal::V4 { .. } => IpNetVal::V4 {
                    net: (lo + u128::from(i) * step) as u32,
                    prefix: new_p,
                },
                IpNetVal::V6 { .. } => IpNetVal::V6 {
                    net: lo + u128::from(i) * step,
                    prefix: new_p,
                },
            };
            out.push(make_ip_net_obj(sub));
        }
        ops::py_get_iter(py_list_val(out))
    });

    let supernet_fn = make_fn("supernet", move |args, kw| {
        let diff = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "prefixlen_diff"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) })
            .unwrap_or(1);
        let new_pref_opt = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "new_prefix"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) });
        let new_p = match new_pref_opt {
            Some(np) => {
                if np < 0 || np > i64::from(prefix) {
                    return raise_exc("ValueError", "new prefix must be shorter");
                }
                np as u8
            }
            None => {
                if diff < 0 || diff > i64::from(prefix) {
                    return raise_exc("ValueError", "prefix length diff out of range");
                }
                (i64::from(prefix) - diff) as u8
            }
        };
        let sup = match net {
            IpNetVal::V4 { net: n, .. } => IpNetVal::V4 {
                net: n & ipv4_mask(new_p),
                prefix: new_p,
            },
            IpNetVal::V6 { net: n, .. } => IpNetVal::V6 {
                net: n & ipv6_mask(new_p),
                prefix: new_p,
            },
        };
        make_ip_net_obj(sup)
    });

    let overlaps_fn = make_fn("overlaps", move |args, _| {
        let Some(other) = args.first().and_then(|&v| extract_payload::<IpNetVal>(v)) else {
            return PyVal::FALSE;
        };
        match (net, *other) {
            (IpNetVal::V4 { .. }, IpNetVal::V4 { .. })
            | (IpNetVal::V6 { .. }, IpNetVal::V6 { .. }) => {
                let (a_lo, a_hi, _, _) = net_bounds(net);
                let (b_lo, b_hi, _, _) = net_bounds(*other);
                PyVal::from_bool(a_lo <= b_hi && b_lo <= a_hi)
            }
            _ => PyVal::FALSE,
        }
    });

    let subnet_of_fn = make_fn("subnet_of", move |args, _| {
        let Some(other) = args.first().and_then(|&v| extract_payload::<IpNetVal>(v)) else {
            return raise_exc("TypeError", "other must be an IP network");
        };
        match (net, *other) {
            (IpNetVal::V4 { .. }, IpNetVal::V4 { .. })
            | (IpNetVal::V6 { .. }, IpNetVal::V6 { .. }) => {
                let (a_lo, a_hi, _, _) = net_bounds(net);
                let (b_lo, b_hi, _, _) = net_bounds(*other);
                PyVal::from_bool(b_lo <= a_lo && a_hi <= b_hi)
            }
            _ => raise_exc("TypeError", "cannot compare different IP versions"),
        }
    });

    let supernet_of_fn = make_fn("supernet_of", move |args, _| {
        let Some(other) = args.first().and_then(|&v| extract_payload::<IpNetVal>(v)) else {
            return raise_exc("TypeError", "other must be an IP network");
        };
        match (net, *other) {
            (IpNetVal::V4 { .. }, IpNetVal::V4 { .. })
            | (IpNetVal::V6 { .. }, IpNetVal::V6 { .. }) => {
                let (a_lo, a_hi, _, _) = net_bounds(net);
                let (b_lo, b_hi, _, _) = net_bounds(*other);
                PyVal::from_bool(a_lo <= b_lo && b_hi <= a_hi)
            }
            _ => raise_exc("TypeError", "cannot compare different IP versions"),
        }
    });

    let eq_fn = make_fn("__eq__", move |args, _| {
        let Some(&o) = args.first() else {
            return PyVal::FALSE;
        };
        PyVal::from_bool(extract_payload::<IpNetVal>(o).is_some_and(|ov| *ov == net))
    });

    let str_c = str_s.clone();
    make_native_obj_with(
        type_name,
        vec![
            ("version".to_owned(), py_int_val(ver)),
            ("prefixlen".to_owned(), py_int_val(i64::from(prefix))),
            (
                "max_prefixlen".to_owned(),
                py_int_val(if ver == 4 { 32 } else { 128 }),
            ),
            ("network_address".to_owned(), make_ip_addr_obj(net_addr)),
            ("broadcast_address".to_owned(), make_ip_addr_obj(bcast_addr)),
            ("netmask".to_owned(), make_ip_addr_obj(mask_addr)),
            ("hostmask".to_owned(), make_ip_addr_obj(hmask_addr)),
            ("num_addresses".to_owned(), make_bigint(num_addrs)),
            ("with_prefixlen".to_owned(), py_str_val(with_prefix)),
            ("with_netmask".to_owned(), py_str_val(with_netmask)),
            ("with_hostmask".to_owned(), py_str_val(with_hostmask)),
            ("hosts".to_owned(), hosts_fn),
            ("subnets".to_owned(), subnets_fn),
            ("supernet".to_owned(), supernet_fn),
            ("overlaps".to_owned(), overlaps_fn),
            ("subnet_of".to_owned(), subnet_of_fn),
            ("supernet_of".to_owned(), supernet_of_fn),
            ("__contains__".to_owned(), contains_fn),
            ("__iter__".to_owned(), iter_fn),
            ("__eq__".to_owned(), eq_fn),
            (
                "__str__".to_owned(),
                make_fn("__str__", move |_, _| py_str_val(str_c.clone())),
            ),
            (
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| py_str_val(repr_s.clone())),
            ),
        ],
        net,
    )
}

fn parse_v4_net(raw: &str, strict: bool) -> Result<(u32, IpNetVal), String> {
    let (addr_s, pref) = match raw.split_once('/') {
        Some((a, m)) => {
            let p = if let Ok(n) = m.parse::<u8>() {
                if n > 32 {
                    return Err(format!("'{m}' is not a valid netmask"));
                }
                n
            } else if let Ok(mask_v) = parse_ipv4(m) {
                let ones = mask_v.leading_ones() as u8;
                if ipv4_mask(ones) == mask_v {
                    ones
                } else {
                    let inv = !mask_v;
                    let inv_ones = inv.leading_ones() as u8;
                    if ipv4_mask(inv_ones) == inv {
                        inv_ones
                    } else {
                        return Err(format!("'{m}' is not a valid netmask"));
                    }
                }
            } else {
                return Err(format!("'{m}' is not a valid netmask"));
            };
            (a, p)
        }
        None => (raw, 32u8),
    };
    let ip = parse_ipv4(addr_s)?;
    let net = ip & ipv4_mask(pref);
    if strict && ip != net {
        return Err(format!("{raw} has host bits set"));
    }
    Ok((ip, IpNetVal::V4 { net, prefix: pref }))
}

fn parse_v6_net(raw: &str, strict: bool) -> Result<(u128, IpNetVal), String> {
    let (addr_s, pref) = match raw.split_once('/') {
        Some((a, m)) => {
            let p = m
                .parse::<u8>()
                .map_err(|_| format!("'{m}' is not a valid netmask"))?;
            if p > 128 {
                return Err(format!("'{m}' is not a valid netmask"));
            }
            (a, p)
        }
        None => (raw, 128u8),
    };
    let ip = parse_ipv6(addr_s)?;
    let net = ip & ipv6_mask(pref);
    if strict && ip != net {
        return Err(format!("{raw} has host bits set"));
    }
    Ok((ip, IpNetVal::V6 { net, prefix: pref }))
}

fn make_ip_iface_obj(ip: IpAddrVal, net: IpNetVal) -> PyVal {
    let (type_name, str_s) = match (ip, net) {
        (IpAddrVal::V4(v), IpNetVal::V4 { prefix, .. }) => {
            ("IPv4Interface", format!("{}/{prefix}", format_ipv4(v)))
        }
        (IpAddrVal::V6(v), IpNetVal::V6 { prefix, .. }) => (
            "IPv6Interface",
            format!("{}/{prefix}", format_ipv6_compressed(v)),
        ),
        _ => ("IPInterface", String::new()),
    };
    let repr_s = format!("{type_name}('{str_s}')");
    let str_c = str_s.clone();
    make_native_obj(
        type_name,
        vec![
            ("ip".to_owned(), make_ip_addr_obj(ip)),
            ("network".to_owned(), make_ip_net_obj(net)),
            ("with_prefixlen".to_owned(), py_str_val(str_s)),
            (
                "__str__".to_owned(),
                make_fn("__str__", move |_, _| py_str_val(str_c.clone())),
            ),
            (
                "__repr__".to_owned(),
                make_fn("__repr__", move |_, _| py_str_val(repr_s.clone())),
            ),
        ],
    )
}

pub(crate) fn build_ipaddress_module() -> PyVal {
    let addr_err = ensure_exc_subclass("AddressValueError", "ValueError");
    let mask_err = ensure_exc_subclass("NetmaskValueError", "ValueError");

    let ipv4_addr_ctor = make_fn("IPv4Address", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("AddressValueError", "missing address");
        };
        if let Some(a) = extract_payload::<IpAddrVal>(v)
            && matches!(*a, IpAddrVal::V4(_))
        {
            return make_ip_addr_obj(*a);
        }
        if let Some(n) = as_i64(v) {
            if (0..=i64::from(u32::MAX)).contains(&n) {
                return make_ip_addr_obj(IpAddrVal::V4(n as u32));
            }
            return raise_exc("AddressValueError", "IPv4 integer out of range");
        }
        if let Some(b) = as_bytes_exact(v) {
            if b.len() == 4 {
                return make_ip_addr_obj(IpAddrVal::V4(u32::from_be_bytes([
                    b[0], b[1], b[2], b[3],
                ])));
            }
            return raise_exc("AddressValueError", "IPv4 bytes must have length 4");
        }
        match parse_ipv4(&fmt::py_str(v)) {
            Ok(ip) => make_ip_addr_obj(IpAddrVal::V4(ip)),
            Err(e) => raise_exc("AddressValueError", e),
        }
    });

    let ipv6_addr_ctor = make_fn("IPv6Address", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("AddressValueError", "missing address");
        };
        if let Some(a) = extract_payload::<IpAddrVal>(v)
            && matches!(*a, IpAddrVal::V6(_))
        {
            return make_ip_addr_obj(*a);
        }
        if let Some(bi) = as_bigint(v) {
            if let Some(n) = bi.to_u128() {
                return make_ip_addr_obj(IpAddrVal::V6(n));
            }
            return raise_exc("AddressValueError", "IPv6 integer out of range");
        }
        if let Some(b) = as_bytes_exact(v) {
            if b.len() == 16 {
                let mut arr = [0u8; 16];
                arr.copy_from_slice(&b);
                return make_ip_addr_obj(IpAddrVal::V6(u128::from_be_bytes(arr)));
            }
            return raise_exc("AddressValueError", "IPv6 bytes must have length 16");
        }
        match parse_ipv6(&fmt::py_str(v)) {
            Ok(ip) => make_ip_addr_obj(IpAddrVal::V6(ip)),
            Err(e) => raise_exc("AddressValueError", e),
        }
    });

    let ip_address_fn = make_fn("ip_address", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("ValueError", "missing address");
        };
        if let Some(a) = extract_payload::<IpAddrVal>(v) {
            return make_ip_addr_obj(*a);
        }
        if let Some(bi) = as_bigint(v) {
            if let Some(n32) = bi.to_u32() {
                return make_ip_addr_obj(IpAddrVal::V4(n32));
            }
            if let Some(n128) = bi.to_u128() {
                return make_ip_addr_obj(IpAddrVal::V6(n128));
            }
            return raise_exc("ValueError", "address integer out of range");
        }
        if let Some(b) = as_bytes_exact(v) {
            if b.len() == 4 {
                return make_ip_addr_obj(IpAddrVal::V4(u32::from_be_bytes([
                    b[0], b[1], b[2], b[3],
                ])));
            }
            if b.len() == 16 {
                let mut arr = [0u8; 16];
                arr.copy_from_slice(&b);
                return make_ip_addr_obj(IpAddrVal::V6(u128::from_be_bytes(arr)));
            }
        }
        let s = fmt::py_str(v);
        if let Ok(ip) = parse_ipv4(&s) {
            return make_ip_addr_obj(IpAddrVal::V4(ip));
        }
        if let Ok(ip) = parse_ipv6(&s) {
            return make_ip_addr_obj(IpAddrVal::V6(ip));
        }
        raise_exc(
            "ValueError",
            format!("'{s}' does not appear to be an IPv4 or IPv6 address"),
        )
    });

    let ipv4_net_ctor = make_fn("IPv4Network", |args, kw| {
        let Some(&v) = args.first() else {
            return raise_exc("ValueError", "missing network");
        };
        let strict = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "strict"))
            .is_none_or(ops::py_truthy);
        match parse_v4_net(&fmt::py_str(v), strict) {
            Ok((_, n)) => make_ip_net_obj(n),
            Err(e) => raise_exc("ValueError", e),
        }
    });

    let ipv6_net_ctor = make_fn("IPv6Network", |args, kw| {
        let Some(&v) = args.first() else {
            return raise_exc("ValueError", "missing network");
        };
        let strict = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "strict"))
            .is_none_or(ops::py_truthy);
        match parse_v6_net(&fmt::py_str(v), strict) {
            Ok((_, n)) => make_ip_net_obj(n),
            Err(e) => raise_exc("ValueError", e),
        }
    });

    let ip_network_fn = make_fn("ip_network", |args, kw| {
        let Some(&v) = args.first() else {
            return raise_exc("ValueError", "missing network");
        };
        let strict = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "strict"))
            .is_none_or(ops::py_truthy);
        let s = fmt::py_str(v);
        if let Ok((_, n)) = parse_v4_net(&s, strict) {
            return make_ip_net_obj(n);
        }
        if let Ok((_, n)) = parse_v6_net(&s, strict) {
            return make_ip_net_obj(n);
        }
        raise_exc(
            "ValueError",
            format!("'{s}' does not appear to be an IPv4 or IPv6 network"),
        )
    });

    let ipv4_iface_ctor = make_fn("IPv4Interface", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match parse_v4_net(&s, false) {
            Ok((ip, net)) => make_ip_iface_obj(IpAddrVal::V4(ip), net),
            Err(e) => raise_exc("AddressValueError", e),
        }
    });

    let ipv6_iface_ctor = make_fn("IPv6Interface", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match parse_v6_net(&s, false) {
            Ok((ip, net)) => make_ip_iface_obj(IpAddrVal::V6(ip), net),
            Err(e) => raise_exc("AddressValueError", e),
        }
    });

    let ip_interface_fn = make_fn("ip_interface", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if let Ok((ip, net)) = parse_v4_net(&s, false) {
            return make_ip_iface_obj(IpAddrVal::V4(ip), net);
        }
        if let Ok((ip, net)) = parse_v6_net(&s, false) {
            return make_ip_iface_obj(IpAddrVal::V6(ip), net);
        }
        raise_exc(
            "ValueError",
            format!("'{s}' does not appear to be an IPv4 or IPv6 interface"),
        )
    });

    make_module(
        "ipaddress",
        vec![
            ("AddressValueError".to_owned(), addr_err),
            ("NetmaskValueError".to_owned(), mask_err),
            ("IPv4Address".to_owned(), ipv4_addr_ctor),
            ("IPv6Address".to_owned(), ipv6_addr_ctor),
            ("IPv4Network".to_owned(), ipv4_net_ctor),
            ("IPv6Network".to_owned(), ipv6_net_ctor),
            ("IPv4Interface".to_owned(), ipv4_iface_ctor),
            ("IPv6Interface".to_owned(), ipv6_iface_ctor),
            ("ip_address".to_owned(), ip_address_fn),
            ("ip_network".to_owned(), ip_network_fn),
            ("ip_interface".to_owned(), ip_interface_fn),
        ],
    )
}

// =========================================================================
// `html`, `html.entities`, `html.parser`
// =========================================================================

fn lookup_html_entity(name: &str) -> Option<&'static str> {
    let trimmed = name.trim_end_matches(';');
    match trimmed {
        "amp" | "AMP" => Some("&"),
        "lt" | "LT" => Some("<"),
        "gt" | "GT" => Some(">"),
        "quot" | "QUOT" => Some("\""),
        "apos" => Some("'"),
        "nbsp" => Some("\u{00a0}"),
        "copy" | "COPY" => Some("\u{00a9}"),
        "reg" | "REG" => Some("\u{00ae}"),
        "trade" => Some("\u{2122}"),
        "mdash" => Some("\u{2014}"),
        "ndash" => Some("\u{2013}"),
        "hellip" => Some("\u{2026}"),
        "laquo" => Some("\u{00ab}"),
        "raquo" => Some("\u{00bb}"),
        "bull" => Some("\u{2022}"),
        "middot" => Some("\u{00b7}"),
        "euro" => Some("\u{20ac}"),
        "pound" => Some("\u{00a3}"),
        "yen" => Some("\u{00a5}"),
        "cent" => Some("\u{00a2}"),
        "deg" => Some("\u{00b0}"),
        "plusmn" => Some("\u{00b1}"),
        "times" => Some("\u{00d7}"),
        "divide" => Some("\u{00f7}"),
        "lsquo" => Some("\u{2018}"),
        "rsquo" => Some("\u{2019}"),
        "ldquo" => Some("\u{201c}"),
        "rdquo" => Some("\u{201d}"),
        _ => None,
    }
}

fn html_escape_str(s: &str, quote: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' if quote => out.push_str("&quot;"),
            '\'' if quote => out.push_str("&#x27;"),
            other => out.push(other),
        }
    }
    out
}

fn html_unescape_str(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&'
            && let Some(semi_rel) = bytes[i + 1..].iter().position(|&b| b == b';')
            && semi_rel > 0
            && semi_rel <= 32
        {
            let entity = &s[i + 1..i + 1 + semi_rel];
            if let Some(num_part) = entity.strip_prefix('#') {
                let cp_opt = if let Some(hex) = num_part
                    .strip_prefix('x')
                    .or_else(|| num_part.strip_prefix('X'))
                {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    num_part.parse::<u32>().ok()
                };
                if let Some(cp) = cp_opt
                    && let Some(c) = char::from_u32(cp)
                {
                    out.push(c);
                    i += semi_rel + 2;
                    continue;
                }
            } else if let Some(repl) = lookup_html_entity(entity) {
                out.push_str(repl);
                i += semi_rel + 2;
                continue;
            }
        }
        if let Some(ch) = s[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

pub(crate) fn build_html_module() -> PyVal {
    let esc = make_fn("escape", |args, kw| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let quote = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "quote"))
            .is_none_or(ops::py_truthy);
        py_str_val(html_escape_str(&s, quote))
    });
    let unesc = make_fn("unescape", |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        py_str_val(html_unescape_str(&s))
    });
    make_module(
        "html",
        vec![
            ("escape".to_owned(), esc),
            ("unescape".to_owned(), unesc),
            ("__path__".to_owned(), py_list_val(Vec::new())),
        ],
    )
}

pub(crate) fn build_html_entities_module() -> PyVal {
    let entries: &[(&str, &str, u32)] = &[
        ("amp", "&", 38),
        ("lt", "<", 60),
        ("gt", ">", 62),
        ("quot", "\"", 34),
        ("apos", "'", 39),
        ("nbsp", "\u{00a0}", 160),
        ("copy", "\u{00a9}", 169),
        ("reg", "\u{00ae}", 174),
        ("mdash", "\u{2014}", 8212),
        ("ndash", "\u{2013}", 8211),
        ("euro", "\u{20ac}", 8364),
    ];
    let mut html5 = Vec::new();
    let mut n2c = Vec::new();
    let mut c2n = Vec::new();
    for &(name, ch, cp) in entries {
        html5.push((py_str_val(format!("{name};")), py_str_val(ch)));
        n2c.push((py_str_val(name), py_int_val(i64::from(cp))));
        c2n.push((py_int_val(i64::from(cp)), py_str_val(name)));
    }
    make_module(
        "html.entities",
        vec![
            ("html5".to_owned(), py_dict_val(html5)),
            ("name2codepoint".to_owned(), py_dict_val(n2c)),
            ("codepoint2name".to_owned(), py_dict_val(c2n)),
        ],
    )
}

struct HtmlParserState {
    buf: String,
    lineno: usize,
    offset: usize,
    convert_charrefs: bool,
    last_starttag_text: Option<String>,
}

fn parse_html_attrs(raw: &str, convert_charrefs: bool) -> Vec<(String, Option<String>)> {
    let mut attrs = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'/' {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
            && bytes[i] != b'>'
        {
            i += 1;
        }
        if i == name_start {
            i += 1;
            continue;
        }
        let name = raw[name_start..i].to_ascii_lowercase();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let val = if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let q = bytes[i];
                i += 1;
                let vs = i;
                while i < bytes.len() && bytes[i] != q {
                    i += 1;
                }
                let s = raw[vs..i].to_owned();
                if i < bytes.len() {
                    i += 1;
                }
                s
            } else {
                let vs = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                    i += 1;
                }
                raw[vs..i].to_owned()
            };
            let decoded = if convert_charrefs {
                html_unescape_str(&val)
            } else {
                val
            };
            attrs.push((name, Some(decoded)));
        } else {
            attrs.push((name, None));
        }
    }
    attrs
}

fn html_parser_ensure_state(self_v: PyVal, convert_charrefs: bool) -> Arc<Mutex<HtmlParserState>> {
    let existing = ops::py_getattr(self_v, "_html_state");
    if !ops::has_exc()
        && let Some(st) = extract_payload::<Arc<Mutex<HtmlParserState>>>(existing)
    {
        return Arc::clone(&st);
    }
    if ops::has_exc() {
        ops::clear_exc();
    }
    let st = Arc::new(Mutex::new(HtmlParserState {
        buf: String::new(),
        lineno: 1,
        offset: 0,
        convert_charrefs,
        last_starttag_text: None,
    }));
    let holder = make_native_obj_with("_HtmlParserState", Vec::new(), Arc::clone(&st));
    ops::py_setattr(self_v, "_html_state", holder);
    st
}

fn html_call_cb(self_v: PyVal, method: &str, args: &[PyVal]) {
    let m = ops::py_getattr(self_v, method);
    if !ops::has_exc() {
        let _ = ops::call_value(m, args, &[]);
    } else {
        ops::clear_exc();
    }
}

fn html_parser_process(self_v: PyVal, st_arc: &Arc<Mutex<HtmlParserState>>, end_of_input: bool) {
    let (data, convert_charrefs) = {
        let Ok(mut st) = st_arc.lock() else {
            return;
        };
        let d = std::mem::take(&mut st.buf);
        (d, st.convert_charrefs)
    };
    let bytes = data.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if ops::has_exc() {
            return;
        }
        if bytes[i] == b'<' {
            let rest = &data[i..];
            if let Some(after_open) = rest.strip_prefix("<!--") {
                if let Some(end_rel) = after_open.find("-->") {
                    let comment = &after_open[..end_rel];
                    html_call_cb(self_v, "handle_comment", &[py_str_val(comment)]);
                    i += 4 + end_rel + 3;
                    continue;
                } else if !end_of_input {
                    if let Ok(mut st) = st_arc.lock() {
                        st.buf = rest.to_owned();
                    }
                    return;
                }
            } else if rest.starts_with("<!") {
                if let Some(gt) = rest.find('>') {
                    let decl = &rest[2..gt];
                    html_call_cb(self_v, "handle_decl", &[py_str_val(decl)]);
                    i += gt + 1;
                    continue;
                } else if !end_of_input {
                    if let Ok(mut st) = st_arc.lock() {
                        st.buf = rest.to_owned();
                    }
                    return;
                }
            } else if rest.starts_with("<?") {
                if let Some(gt) = rest.find('>') {
                    let pi = &rest[2..gt];
                    html_call_cb(self_v, "handle_pi", &[py_str_val(pi)]);
                    i += gt + 1;
                    continue;
                }
            } else if rest.starts_with("</") {
                if let Some(gt) = rest.find('>') {
                    let tag = rest[2..gt].trim().to_ascii_lowercase();
                    html_call_cb(self_v, "handle_endtag", &[py_str_val(tag)]);
                    i += gt + 1;
                    continue;
                } else if !end_of_input {
                    if let Ok(mut st) = st_arc.lock() {
                        st.buf = rest.to_owned();
                    }
                    return;
                }
            } else if let Some(gt) = rest.find('>') {
                let raw_tag = &rest[..=gt];
                let inner = rest[1..gt].trim();
                let self_closing = inner.ends_with('/');
                let inner_clean = inner.trim_end_matches('/').trim();
                let (tag_raw, attr_raw) = match inner_clean.find(|c: char| c.is_ascii_whitespace())
                {
                    Some(sp) => (&inner_clean[..sp], &inner_clean[sp..]),
                    None => (inner_clean, ""),
                };
                if !tag_raw.is_empty() && tag_raw.as_bytes()[0].is_ascii_alphabetic() {
                    let tag = tag_raw.to_ascii_lowercase();
                    let attrs = parse_html_attrs(attr_raw, convert_charrefs);
                    let py_attrs = py_list_val(
                        attrs
                            .into_iter()
                            .map(|(k, v)| {
                                py_tuple_val(vec![py_str_val(k), v.map_or(PyVal::NONE, py_str_val)])
                            })
                            .collect(),
                    );
                    if let Ok(mut st) = st_arc.lock() {
                        st.last_starttag_text = Some(raw_tag.to_owned());
                    }
                    if self_closing {
                        html_call_cb(self_v, "handle_startendtag", &[py_str_val(tag), py_attrs]);
                    } else {
                        html_call_cb(self_v, "handle_starttag", &[py_str_val(tag), py_attrs]);
                    }
                    i += gt + 1;
                    continue;
                }
            } else if !end_of_input {
                if let Ok(mut st) = st_arc.lock() {
                    st.buf = rest.to_owned();
                }
                return;
            }
        }
        let next_lt = data[i + 1..]
            .find('<')
            .map_or(bytes.len(), |rel| i + 1 + rel);
        let text = &data[i..next_lt];
        let payload = if convert_charrefs {
            html_unescape_str(text)
        } else {
            text.to_owned()
        };
        if !payload.is_empty() {
            html_call_cb(self_v, "handle_data", &[py_str_val(payload)]);
        }
        if let Ok(mut st) = st_arc.lock() {
            let nl = text.bytes().filter(|&b| b == b'\n').count();
            st.lineno += nl;
            if let Some(last_nl) = text.rfind('\n') {
                st.offset = text.len() - last_nl - 1;
            } else {
                st.offset += text.len();
            }
        }
        i = next_lt;
    }
}

pub(crate) fn build_html_parser_module() -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));

    let init_fn = make_method_desc(
        "__init__",
        Arc::new(|self_v, _args, kw| {
            let convert = kw_get(kw, "convert_charrefs").is_none_or(ops::py_truthy);
            let _ = html_parser_ensure_state(self_v, convert);
            PyVal::NONE
        }),
    );
    let reset_fn = make_method_desc(
        "reset",
        Arc::new(|self_v, _, _| {
            let st_arc = html_parser_ensure_state(self_v, true);
            if let Ok(mut st) = st_arc.lock() {
                st.buf.clear();
                st.lineno = 1;
                st.offset = 0;
                st.last_starttag_text = None;
            }
            PyVal::NONE
        }),
    );
    let feed_fn = make_method_desc(
        "feed",
        Arc::new(|self_v, args, _| {
            let chunk = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let st_arc = html_parser_ensure_state(self_v, true);
            if let Ok(mut st) = st_arc.lock() {
                st.buf.push_str(&chunk);
            }
            html_parser_process(self_v, &st_arc, false);
            PyVal::NONE
        }),
    );
    let close_fn = make_method_desc(
        "close",
        Arc::new(|self_v, _, _| {
            let st_arc = html_parser_ensure_state(self_v, true);
            html_parser_process(self_v, &st_arc, true);
            PyVal::NONE
        }),
    );
    let getpos_fn = make_method_desc(
        "getpos",
        Arc::new(|self_v, _, _| {
            let st_arc = html_parser_ensure_state(self_v, true);
            let (l, o) = st_arc
                .lock()
                .ok()
                .map_or((1, 0), |st| (st.lineno, st.offset));
            py_tuple_val(vec![py_int_val(l as i64), py_int_val(o as i64)])
        }),
    );
    let get_starttag_text_fn = make_method_desc(
        "get_starttag_text",
        Arc::new(|self_v, _, _| {
            let st_arc = html_parser_ensure_state(self_v, true);
            st_arc
                .lock()
                .ok()
                .and_then(|st| st.last_starttag_text.clone())
                .map_or(PyVal::NONE, py_str_val)
        }),
    );
    let noop = |name: &'static str| make_method_desc(name, Arc::new(|_, _, _| PyVal::NONE));

    let cls_dict = py_dict_val(vec![
        (py_str_val("__init__"), init_fn),
        (py_str_val("reset"), reset_fn),
        (py_str_val("feed"), feed_fn),
        (py_str_val("close"), close_fn),
        (py_str_val("getpos"), getpos_fn),
        (py_str_val("get_starttag_text"), get_starttag_text_fn),
        (py_str_val("handle_starttag"), noop("handle_starttag")),
        (py_str_val("handle_endtag"), noop("handle_endtag")),
        (py_str_val("handle_startendtag"), noop("handle_startendtag")),
        (py_str_val("handle_data"), noop("handle_data")),
        (py_str_val("handle_comment"), noop("handle_comment")),
        (py_str_val("handle_decl"), noop("handle_decl")),
        (py_str_val("handle_pi"), noop("handle_pi")),
        (py_str_val("handle_entityref"), noop("handle_entityref")),
        (py_str_val("handle_charref"), noop("handle_charref")),
    ]);
    let html_parser_cls =
        pyc_rt::object_model::build_class("HTMLParser", &[obj_cls], cls_dict, &[]);
    make_module(
        "html.parser",
        vec![("HTMLParser".to_owned(), html_parser_cls)],
    )
}

// =========================================================================
// `xml`, `xml.etree`, `xml.etree.ElementTree`
// =========================================================================

struct XmlElemInner {
    tag: String,
    attrib: Vec<(String, String)>,
    text: Option<String>,
    tail: Option<String>,
    children: Vec<Arc<Mutex<XmlElemInner>>>,
}

type XmlNode = Arc<Mutex<XmlElemInner>>;

static XML_NS_REGISTRY: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();

fn xml_ns_registry() -> &'static Mutex<HashMap<String, String>> {
    XML_NS_REGISTRY.get_or_init(|| {
        let mut m = HashMap::new();
        m.insert(
            "http://www.w3.org/XML/1998/namespace".to_owned(),
            "xml".to_owned(),
        );
        m.insert("http://www.w3.org/1999/xhtml".to_owned(), "html".to_owned());
        m.insert(
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#".to_owned(),
            "rdf".to_owned(),
        );
        m.insert(
            "http://schemas.xmlsoap.org/wsdl/".to_owned(),
            "wsdl".to_owned(),
        );
        Mutex::new(m)
    })
}

fn xml_unescape(s: &str) -> String {
    html_unescape_str(s)
}

fn xml_escape_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
    out
}

fn xml_escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            other => out.push(other),
        }
    }
    out
}

struct XmlParser<'a> {
    src: &'a str,
    pos: usize,
    ns_stack: Vec<HashMap<String, String>>,
}

impl<'a> XmlParser<'a> {
    fn new(src: &'a str) -> Self {
        let trimmed = src.strip_prefix('\u{feff}').unwrap_or(src);
        let mut root_ns = HashMap::new();
        root_ns.insert(
            "xml".to_owned(),
            "http://www.w3.org/XML/1998/namespace".to_owned(),
        );
        Self {
            src: trimmed,
            pos: 0,
            ns_stack: vec![root_ns],
        }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn resolve_ns(&self, prefix: &str) -> Option<String> {
        for frame in self.ns_stack.iter().rev() {
            if let Some(uri) = frame.get(prefix) {
                return Some(uri.clone());
            }
        }
        None
    }

    fn expand_qname(&self, name: &str, is_attr: bool) -> String {
        if let Some((pfx, local)) = name.split_once(':') {
            if let Some(uri) = self.resolve_ns(pfx)
                && !uri.is_empty()
            {
                return format!("{{{uri}}}{local}");
            }
            return name.to_owned();
        }
        if !is_attr
            && let Some(uri) = self.resolve_ns("")
            && !uri.is_empty()
        {
            return format!("{{{uri}}}{name}");
        }
        name.to_owned()
    }

    fn skip_prolog_misc(&mut self) -> Result<(), String> {
        loop {
            self.skip_ws();
            if self.rest().starts_with("<?") {
                let end = self
                    .rest()
                    .find("?>")
                    .ok_or_else(|| "unclosed processing instruction".to_owned())?;
                self.pos += end + 2;
            } else if self.rest().starts_with("<!--") {
                let end = self
                    .rest()
                    .find("-->")
                    .ok_or_else(|| "unclosed XML comment".to_owned())?;
                self.pos += end + 3;
            } else if self.rest().starts_with("<!DOCTYPE") {
                let end = self
                    .rest()
                    .find('>')
                    .ok_or_else(|| "unclosed DOCTYPE".to_owned())?;
                self.pos += end + 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn read_name(&mut self) -> Result<String, String> {
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_whitespace() || matches!(ch, '<' | '>' | '/' | '=' | '"' | '\'' | '?') {
                break;
            }
            self.pos += ch.len_utf8();
        }
        if self.pos == start {
            return Err(format!("expected XML name at byte {}", self.pos));
        }
        Ok(self.src[start..self.pos].to_owned())
    }

    fn parse_element(&mut self) -> Result<XmlNode, String> {
        if !self.rest().starts_with('<') {
            return Err(format!("expected '<' at byte {}", self.pos));
        }
        self.pos += 1;
        let raw_tag = self.read_name()?;
        let mut raw_attrs: Vec<(String, String)> = Vec::new();
        let mut new_ns: HashMap<String, String> = HashMap::new();
        let mut self_closing = false;

        loop {
            self.skip_ws();
            if self.rest().starts_with("/>") {
                self.pos += 2;
                self_closing = true;
                break;
            }
            if self.rest().starts_with('>') {
                self.pos += 1;
                break;
            }
            if self.rest().is_empty() {
                return Err("unclosed start tag".to_owned());
            }
            let aname = self.read_name()?;
            self.skip_ws();
            if !self.rest().starts_with('=') {
                return Err(format!("expected '=' after attribute '{aname}'"));
            }
            self.pos += 1;
            self.skip_ws();
            let quote = self
                .rest()
                .chars()
                .next()
                .filter(|&c| c == '"' || c == '\'')
                .ok_or_else(|| format!("expected quoted value for attribute '{aname}'"))?;
            self.pos += 1;
            let vs = self.pos;
            let end_rel = self
                .rest()
                .find(quote)
                .ok_or_else(|| format!("unterminated attribute '{aname}'"))?;
            let aval = xml_unescape(&self.src[vs..vs + end_rel]);
            self.pos += end_rel + 1;

            if aname == "xmlns" {
                new_ns.insert(String::new(), aval);
            } else if let Some(pfx) = aname.strip_prefix("xmlns:") {
                new_ns.insert(pfx.to_owned(), aval);
            } else {
                raw_attrs.push((aname, aval));
            }
        }

        self.ns_stack.push(new_ns);
        let tag = self.expand_qname(&raw_tag, false);
        let attrib: Vec<(String, String)> = raw_attrs
            .into_iter()
            .map(|(k, v)| (self.expand_qname(&k, true), v))
            .collect();

        let mut text: Option<String> = None;
        let mut children: Vec<XmlNode> = Vec::new();

        if !self_closing {
            loop {
                if self.rest().is_empty() {
                    return Err(format!("unclosed element <{raw_tag}>"));
                }
                if self.rest().starts_with("</") {
                    self.pos += 2;
                    let close_raw = self.read_name()?;
                    self.skip_ws();
                    if !self.rest().starts_with('>') {
                        return Err(format!("expected '>' closing </{close_raw}>"));
                    }
                    self.pos += 1;
                    if close_raw != raw_tag {
                        return Err(format!(
                            "mismatched tag: expected </{raw_tag}>, got </{close_raw}>"
                        ));
                    }
                    break;
                }
                if self.rest().starts_with("<!--") {
                    let end = self
                        .rest()
                        .find("-->")
                        .ok_or_else(|| "unclosed comment".to_owned())?;
                    self.pos += end + 3;
                    continue;
                }
                if self.rest().starts_with("<?") {
                    let end = self
                        .rest()
                        .find("?>")
                        .ok_or_else(|| "unclosed PI".to_owned())?;
                    self.pos += end + 2;
                    continue;
                }
                if self.rest().starts_with("<![CDATA[") {
                    self.pos += 9;
                    let end = self
                        .rest()
                        .find("]]>")
                        .ok_or_else(|| "unclosed CDATA".to_owned())?;
                    let cdata = self.src[self.pos..self.pos + end].to_owned();
                    self.pos += end + 3;
                    Self::append_text(&mut text, &children, &cdata);
                    continue;
                }
                if self.rest().starts_with('<') {
                    let child = self.parse_element()?;
                    children.push(child);
                    continue;
                }
                let next_lt = self.rest().find('<').unwrap_or(self.rest().len());
                let chunk = xml_unescape(&self.src[self.pos..self.pos + next_lt]);
                self.pos += next_lt;
                Self::append_text(&mut text, &children, &chunk);
            }
        }

        let _ = self.ns_stack.pop();
        Ok(Arc::new(Mutex::new(XmlElemInner {
            tag,
            attrib,
            text,
            tail: None,
            children,
        })))
    }

    fn append_text(text: &mut Option<String>, children: &[XmlNode], chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if let Some(last) = children.last() {
            if let Ok(mut g) = last.lock() {
                match g.tail {
                    Some(ref mut t) => t.push_str(chunk),
                    None => g.tail = Some(chunk.to_owned()),
                }
            }
        } else {
            match text {
                Some(t) => t.push_str(chunk),
                None => *text = Some(chunk.to_owned()),
            }
        }
    }
}

fn xml_parse_str(src: &str) -> Result<XmlNode, String> {
    let mut p = XmlParser::new(src);
    p.skip_prolog_misc()?;
    let root = p.parse_element()?;
    p.skip_prolog_misc()?;
    if !p.rest().is_empty() {
        return Err("junk after document element".to_owned());
    }
    Ok(root)
}

fn xml_collect_ns_uris(node: &XmlNode, uris: &mut Vec<String>) {
    let Ok(g) = node.lock() else {
        return;
    };
    let mut check = |name: &str| {
        if let Some(rest) = name.strip_prefix('{')
            && let Some((uri, _)) = rest.split_once('}')
            && !uris.iter().any(|u| u == uri)
        {
            uris.push(uri.to_owned());
        }
    };
    check(&g.tag);
    for (k, _) in &g.attrib {
        check(k);
    }
    let kids = g.children.clone();
    drop(g);
    for k in &kids {
        xml_collect_ns_uris(k, uris);
    }
}

fn xml_serialize_node(
    node: &XmlNode,
    ns_map: &HashMap<String, String>,
    is_root: bool,
    out: &mut String,
) {
    let Ok(g) = node.lock() else {
        return;
    };
    let fmt_name = |name: &str| -> String {
        if let Some(rest) = name.strip_prefix('{')
            && let Some((uri, local)) = rest.split_once('}')
            && let Some(pfx) = ns_map.get(uri)
        {
            if pfx.is_empty() {
                return local.to_owned();
            }
            return format!("{pfx}:{local}");
        }
        name.to_owned()
    };
    let qtag = fmt_name(&g.tag);
    out.push('<');
    out.push_str(&qtag);
    if is_root {
        let mut ns_pairs: Vec<(&String, &String)> = ns_map.iter().collect();
        ns_pairs.sort_by(|a, b| a.1.cmp(b.1));
        for (uri, pfx) in ns_pairs {
            if pfx == "xml" {
                continue;
            }
            if pfx.is_empty() {
                out.push_str(&format!(" xmlns=\"{}\"", xml_escape_attr(uri)));
            } else {
                out.push_str(&format!(" xmlns:{pfx}=\"{}\"", xml_escape_attr(uri)));
            }
        }
    }
    for (k, v) in &g.attrib {
        out.push(' ');
        out.push_str(&fmt_name(k));
        out.push_str("=\"");
        out.push_str(&xml_escape_attr(v));
        out.push('"');
    }
    let kids = g.children.clone();
    let text = g.text.clone();
    let tail = g.tail.clone();
    drop(g);

    if text.is_none() && kids.is_empty() {
        out.push_str(" />");
    } else {
        out.push('>');
        if let Some(t) = text {
            out.push_str(&xml_escape_text(&t));
        }
        for child in &kids {
            xml_serialize_node(child, ns_map, false, out);
        }
        out.push_str("</");
        out.push_str(&qtag);
        out.push('>');
    }
    if let Some(tl) = tail {
        out.push_str(&xml_escape_text(&tl));
    }
}

fn xml_tostring(node: &XmlNode) -> String {
    let mut uris = Vec::new();
    xml_collect_ns_uris(node, &mut uris);
    let mut ns_map: HashMap<String, String> = HashMap::new();
    let mut next_ns = 0usize;
    let reg = xml_ns_registry().lock().ok();
    for uri in uris {
        if let Some(ref r) = reg
            && let Some(pfx) = r.get(&uri)
        {
            ns_map.insert(uri, pfx.clone());
            continue;
        }
        ns_map.insert(uri, format!("ns{next_ns}"));
        next_ns += 1;
    }
    drop(reg);
    let mut out = String::new();
    xml_serialize_node(node, &ns_map, true, &mut out);
    out
}

fn xml_expand_xpath_tag(tag: &str, namespaces: &HashMap<String, String>) -> String {
    if tag == "*" || tag.starts_with('{') {
        return tag.to_owned();
    }
    if let Some((pfx, local)) = tag.split_once(':') {
        if let Some(uri) = namespaces.get(pfx)
            && !uri.is_empty()
        {
            return format!("{{{uri}}}{local}");
        }
    } else if let Some(uri) = namespaces.get("")
        && !uri.is_empty()
    {
        return format!("{{{uri}}}{tag}");
    }
    tag.to_owned()
}

fn xml_collect_descendants(node: &XmlNode, out: &mut Vec<XmlNode>) {
    let kids = node
        .lock()
        .ok()
        .map(|g| g.children.clone())
        .unwrap_or_default();
    for k in kids {
        out.push(Arc::clone(&k));
        xml_collect_descendants(&k, out);
    }
}

fn xml_xpath_findall(
    root: &XmlNode,
    path: &str,
    namespaces: &HashMap<String, String>,
) -> Vec<XmlNode> {
    let mut current: Vec<XmlNode> = vec![Arc::clone(root)];
    let mut rem = path.trim();
    if rem == "." || rem.is_empty() {
        return current;
    }
    if rem.starts_with(".//") {
        rem = &rem[1..];
    } else if let Some(stripped) = rem.strip_prefix("./") {
        rem = stripped;
    }
    // Split path into steps preserving `//` recursive descent markers.
    let mut steps: Vec<(bool, String)> = Vec::new();
    let bytes = rem.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let mut recursive = false;
        if rem[i..].starts_with("//") {
            recursive = true;
            i += 2;
        } else if bytes[i] == b'/' {
            i += 1;
        }
        let start = i;
        let mut bracket_depth = 0usize;
        let mut brace_depth = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b'{' => brace_depth += 1,
                b'}' => brace_depth = brace_depth.saturating_sub(1),
                b'/' if bracket_depth == 0 && brace_depth == 0 => break,
                _ => {}
            }
            i += 1;
        }
        let seg = &rem[start..i];
        if !seg.is_empty() {
            steps.push((recursive, seg.to_owned()));
        }
    }

    for (recursive, seg) in steps {
        if seg == "." {
            continue;
        }
        let (raw_tag, pred_opt) = match seg.split_once('[') {
            Some((t, rest)) => (t, rest.strip_suffix(']')),
            None => (seg.as_str(), None),
        };
        let want_tag = xml_expand_xpath_tag(raw_tag, namespaces);
        let mut next = Vec::new();
        for node in &current {
            let candidates = if recursive {
                let mut desc = Vec::new();
                xml_collect_descendants(node, &mut desc);
                desc
            } else {
                node.lock()
                    .ok()
                    .map(|g| g.children.clone())
                    .unwrap_or_default()
            };
            let mut matched: Vec<XmlNode> = candidates
                .into_iter()
                .filter(|c| {
                    c.lock()
                        .ok()
                        .is_some_and(|g| want_tag == "*" || g.tag == want_tag)
                })
                .collect();
            if let Some(pred) = pred_opt {
                if let Some(attr_expr) = pred.strip_prefix('@') {
                    if let Some((ak, av_raw)) = attr_expr.split_once('=') {
                        let av = av_raw.trim().trim_matches('\'').trim_matches('"');
                        let ak_exp = xml_expand_xpath_tag(ak.trim(), namespaces);
                        matched.retain(|c| {
                            c.lock().ok().is_some_and(|g| {
                                g.attrib.iter().any(|(k, v)| k == &ak_exp && v == av)
                            })
                        });
                    } else {
                        let ak_exp = xml_expand_xpath_tag(attr_expr.trim(), namespaces);
                        matched.retain(|c| {
                            c.lock()
                                .ok()
                                .is_some_and(|g| g.attrib.iter().any(|(k, _)| k == &ak_exp))
                        });
                    }
                } else if pred == "last()" {
                    if let Some(last) = matched.pop() {
                        matched = vec![last];
                    }
                } else if let Ok(idx1) = pred.parse::<usize>() {
                    if idx1 >= 1 && idx1 <= matched.len() {
                        let chosen = matched.swap_remove(idx1 - 1);
                        matched = vec![chosen];
                    } else {
                        matched.clear();
                    }
                } else if let Some((ctag, cval_raw)) = pred.split_once('=') {
                    let cval = cval_raw.trim().trim_matches('\'').trim_matches('"');
                    let ctag_exp = xml_expand_xpath_tag(ctag.trim(), namespaces);
                    matched.retain(|c| {
                        c.lock().ok().is_some_and(|g| {
                            g.children.iter().any(|ch| {
                                ch.lock().ok().is_some_and(|cg| {
                                    cg.tag == ctag_exp && cg.text.as_deref().unwrap_or("") == cval
                                })
                            })
                        })
                    });
                }
            }
            next.extend(matched);
        }
        current = next;
    }
    current
}

fn extract_ns_dict(v: PyVal) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if v.is_none() {
        return map;
    }
    if let Some(id) = v.as_obj()
        && let Some(ps) = pyc_rt::arena::with_obj(id, |o| match o {
            PyObject::Dict(d) => Some(d.pairs_vec()),
            _ => None,
        })
        .flatten()
    {
        for (k, val) in ps {
            map.insert(fmt::py_str(k), fmt::py_str(val));
        }
    }
    map
}

fn make_xml_elem_obj(node: XmlNode) -> PyVal {
    let n_tag = Arc::clone(&node);
    let n_attrib = Arc::clone(&node);
    let n_text = Arc::clone(&node);
    let n_tail = Arc::clone(&node);
    let n_get = Arc::clone(&node);
    let n_set = Arc::clone(&node);
    let n_keys = Arc::clone(&node);
    let n_items = Arc::clone(&node);
    let n_append = Arc::clone(&node);
    let n_remove = Arc::clone(&node);
    let n_find = Arc::clone(&node);
    let n_findall = Arc::clone(&node);
    let n_findtext = Arc::clone(&node);
    let n_iter = Arc::clone(&node);
    let n_itertext = Arc::clone(&node);
    let n_len = Arc::clone(&node);
    let n_getitem = Arc::clone(&node);
    let n_pyiter = Arc::clone(&node);
    let n_getattr = Arc::clone(&node);
    let n_setattr = Arc::clone(&node);
    let n_repr = Arc::clone(&node);

    let get_fn = make_fn("get", move |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args.get(1).copied().unwrap_or(PyVal::NONE);
        n_get
            .lock()
            .ok()
            .and_then(|g| {
                g.attrib
                    .iter()
                    .find(|(k, _)| k == &key)
                    .map(|(_, v)| py_str_val(v.clone()))
            })
            .unwrap_or(default)
    });

    let set_fn = make_fn("set", move |args, _| {
        if args.len() >= 2 {
            let k = fmt::py_str(args[0]);
            let v = fmt::py_str(args[1]);
            if let Ok(mut g) = n_set.lock() {
                if let Some((_, ev)) = g.attrib.iter_mut().find(|(ek, _)| ek == &k) {
                    *ev = v;
                } else {
                    g.attrib.push((k, v));
                }
            }
        }
        PyVal::NONE
    });

    let keys_fn = make_fn("keys", move |_, _| {
        let ks = n_keys
            .lock()
            .ok()
            .map(|g| {
                g.attrib
                    .iter()
                    .map(|(k, _)| py_str_val(k.clone()))
                    .collect()
            })
            .unwrap_or_default();
        py_list_val(ks)
    });

    let items_fn = make_fn("items", move |_, _| {
        let ps = n_items
            .lock()
            .ok()
            .map(|g| {
                g.attrib
                    .iter()
                    .map(|(k, v)| py_tuple_val(vec![py_str_val(k.clone()), py_str_val(v.clone())]))
                    .collect()
            })
            .unwrap_or_default();
        py_list_val(ps)
    });

    let append_fn = make_fn("append", move |args, _| {
        if let Some(&cv) = args.first()
            && let Some(child) = extract_payload::<XmlNode>(cv)
            && let Ok(mut g) = n_append.lock()
        {
            g.children.push(Arc::clone(&child));
        }
        PyVal::NONE
    });

    let remove_fn = make_fn("remove", move |args, _| {
        if let Some(&cv) = args.first()
            && let Some(child) = extract_payload::<XmlNode>(cv)
            && let Ok(mut g) = n_remove.lock()
            && let Some(idx) = g.children.iter().position(|c| Arc::ptr_eq(c, &child))
        {
            g.children.remove(idx);
            return PyVal::NONE;
        }
        raise_exc("ValueError", "list.remove(x): x not in list")
    });

    let find_fn = make_fn("find", move |args, kw| {
        let path = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let ns = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "namespaces"))
            .map_or_else(HashMap::new, extract_ns_dict);
        xml_xpath_findall(&n_find, &path, &ns)
            .into_iter()
            .next()
            .map_or(PyVal::NONE, make_xml_elem_obj)
    });

    let findall_fn = make_fn("findall", move |args, kw| {
        let path = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let ns = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "namespaces"))
            .map_or_else(HashMap::new, extract_ns_dict);
        let found: Vec<PyVal> = xml_xpath_findall(&n_findall, &path, &ns)
            .into_iter()
            .map(make_xml_elem_obj)
            .collect();
        py_list_val(found)
    });

    let findtext_fn = make_fn("findtext", move |args, kw| {
        let path = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "default"))
            .unwrap_or(PyVal::NONE);
        let ns = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "namespaces"))
            .map_or_else(HashMap::new, extract_ns_dict);
        if let Some(node) = xml_xpath_findall(&n_findtext, &path, &ns)
            .into_iter()
            .next()
        {
            let txt = node
                .lock()
                .ok()
                .and_then(|g| g.text.clone())
                .unwrap_or_default();
            py_str_val(txt)
        } else {
            default
        }
    });

    let iter_fn = make_fn("iter", move |args, _| {
        let filter_tag = args
            .first()
            .filter(|v| !v.is_none())
            .map(|&v| fmt::py_str(v));
        let mut all = vec![Arc::clone(&n_iter)];
        xml_collect_descendants(&n_iter, &mut all);
        let out: Vec<PyVal> = all
            .into_iter()
            .filter(|n| match filter_tag {
                Some(ref t) if t != "*" => n.lock().ok().is_some_and(|g| &g.tag == t),
                _ => true,
            })
            .map(make_xml_elem_obj)
            .collect();
        ops::py_get_iter(py_list_val(out))
    });

    let itertext_fn = make_fn("itertext", move |_, _| {
        fn collect_txt(n: &XmlNode, out: &mut Vec<PyVal>) {
            let (txt, kids, tail) = n.lock().ok().map_or((None, Vec::new(), None), |g| {
                (g.text.clone(), g.children.clone(), g.tail.clone())
            });
            if let Some(t) = txt
                && !t.is_empty()
            {
                out.push(py_str_val(t));
            }
            for k in &kids {
                collect_txt(k, out);
            }
            if let Some(tl) = tail
                && !tl.is_empty()
            {
                out.push(py_str_val(tl));
            }
        }
        let mut out = Vec::new();
        collect_txt(&n_itertext, &mut out);
        ops::py_get_iter(py_list_val(out))
    });

    let len_fn = make_fn("__len__", move |_, _| {
        let len = n_len.lock().ok().map_or(0, |g| g.children.len());
        py_int_val(len as i64)
    });

    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let Some(idx) = args.first().and_then(|&v| as_i64(v)) else {
            return raise_exc("TypeError", "Element indices must be integers");
        };
        let Ok(g) = n_getitem.lock() else {
            return raise_exc("IndexError", "child index out of range");
        };
        let r = if idx < 0 {
            g.children.len() as i64 + idx
        } else {
            idx
        };
        if r >= 0 && (r as usize) < g.children.len() {
            make_xml_elem_obj(Arc::clone(&g.children[r as usize]))
        } else {
            raise_exc("IndexError", "child index out of range")
        }
    });

    let pyiter_fn = make_fn("__iter__", move |_, _| {
        let kids: Vec<PyVal> = n_pyiter
            .lock()
            .ok()
            .map(|g| g.children.iter().cloned().map(make_xml_elem_obj).collect())
            .unwrap_or_default();
        ops::py_get_iter(py_list_val(kids))
    });

    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let Ok(g) = n_getattr.lock() else {
            return raise_exc("AttributeError", attr);
        };
        match attr.as_str() {
            "tag" => py_str_val(g.tag.clone()),
            "text" => g
                .text
                .as_ref()
                .map_or(PyVal::NONE, |t| py_str_val(t.clone())),
            "tail" => g
                .tail
                .as_ref()
                .map_or(PyVal::NONE, |t| py_str_val(t.clone())),
            "attrib" => py_dict_val(
                g.attrib
                    .iter()
                    .map(|(k, v)| (py_str_val(k.clone()), py_str_val(v.clone())))
                    .collect(),
            ),
            _ => raise_exc(
                "AttributeError",
                format!("'Element' object has no attribute '{attr}'"),
            ),
        }
    });

    let setattr_fn = make_fn("__setattr__", move |args, _| {
        if args.len() >= 2 {
            let attr = fmt::py_str(args[0]);
            let val = args[1];
            if let Ok(mut g) = n_setattr.lock() {
                match attr.as_str() {
                    "tag" => g.tag = fmt::py_str(val),
                    "text" => {
                        g.text = if val.is_none() {
                            None
                        } else {
                            Some(fmt::py_str(val))
                        }
                    }
                    "tail" => {
                        g.tail = if val.is_none() {
                            None
                        } else {
                            Some(fmt::py_str(val))
                        }
                    }
                    _ => {}
                }
            }
        }
        PyVal::NONE
    });

    let repr_fn = make_fn("__repr__", move |_, _| {
        let tag = n_repr
            .lock()
            .ok()
            .map_or_else(String::new, |g| g.tag.clone());
        py_str_val(format!("<Element '{tag}'>"))
    });

    // Keep tag/text/tail/attrib synchronized via __getattr__ & __setattr__ (do not hardcode stale snapshots).
    let _ = (n_tag, n_attrib, n_text, n_tail);

    make_native_obj_with(
        "Element",
        vec![
            ("get".to_owned(), get_fn),
            ("set".to_owned(), set_fn),
            ("keys".to_owned(), keys_fn),
            ("items".to_owned(), items_fn),
            ("append".to_owned(), append_fn),
            ("remove".to_owned(), remove_fn),
            ("find".to_owned(), find_fn),
            ("findall".to_owned(), findall_fn),
            ("findtext".to_owned(), findtext_fn),
            ("iter".to_owned(), iter_fn),
            ("itertext".to_owned(), itertext_fn),
            ("__len__".to_owned(), len_fn),
            ("__getitem__".to_owned(), getitem_fn),
            ("__iter__".to_owned(), pyiter_fn),
            ("__getattr__".to_owned(), getattr_fn),
            ("__setattr__".to_owned(), setattr_fn),
            ("__repr__".to_owned(), repr_fn),
        ],
        node,
    )
}

fn make_element_tree_obj(root_opt: Option<XmlNode>) -> PyVal {
    let root_arc = Arc::new(Mutex::new(root_opt));
    let r1 = Arc::clone(&root_arc);
    let getroot = make_fn("getroot", move |_, _| {
        r1.lock()
            .ok()
            .and_then(|g| g.clone())
            .map_or(PyVal::NONE, make_xml_elem_obj)
    });
    let r2 = Arc::clone(&root_arc);
    let find_fn = make_fn("find", move |args, kw| {
        let path = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let ns = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "namespaces"))
            .map_or_else(HashMap::new, extract_ns_dict);
        let Some(root) = r2.lock().ok().and_then(|g| g.clone()) else {
            return PyVal::NONE;
        };
        xml_xpath_findall(&root, &path, &ns)
            .into_iter()
            .next()
            .map_or(PyVal::NONE, make_xml_elem_obj)
    });
    let r3 = Arc::clone(&root_arc);
    let findall_fn = make_fn("findall", move |args, kw| {
        let path = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let ns = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "namespaces"))
            .map_or_else(HashMap::new, extract_ns_dict);
        let Some(root) = r3.lock().ok().and_then(|g| g.clone()) else {
            return py_list_val(Vec::new());
        };
        py_list_val(
            xml_xpath_findall(&root, &path, &ns)
                .into_iter()
                .map(make_xml_elem_obj)
                .collect(),
        )
    });
    let r4 = Arc::clone(&root_arc);
    let write_fn = make_fn("write", move |args, kw| {
        let Some(&target) = args.first() else {
            return raise_exc("TypeError", "write() requires a file path or file object");
        };
        let xml_decl = kw_get(kw, "xml_declaration").is_some_and(ops::py_truthy);
        let Some(root) = r4.lock().ok().and_then(|g| g.clone()) else {
            return PyVal::NONE;
        };
        let mut s = String::new();
        if xml_decl {
            s.push_str("<?xml version='1.0' encoding='utf-8'?>\n");
        }
        s.push_str(&xml_tostring(&root));
        if let Some(path) = as_str_exact(target) {
            if let Err(e) = std::fs::write(&path, s.as_bytes()) {
                return raise_exc("OSError", e.to_string());
            }
        } else {
            let wm = ops::py_getattr(target, "write");
            if !ops::has_exc() {
                let _ = ops::call_value(wm, &[py_bytes_val(s.into_bytes())], &[]);
            }
        }
        PyVal::NONE
    });
    make_native_obj(
        "ElementTree",
        vec![
            ("getroot".to_owned(), getroot),
            ("find".to_owned(), find_fn),
            ("findall".to_owned(), findall_fn),
            ("write".to_owned(), write_fn),
        ],
    )
}

pub(crate) fn build_xml_pkg_module(name: &str) -> PyVal {
    make_module(name, vec![("__path__".to_owned(), py_list_val(Vec::new()))])
}

pub(crate) fn build_xml_etree_module() -> PyVal {
    let parse_err = ensure_exc_subclass("ParseError", "SyntaxError");

    let elem_ctor = make_fn("Element", |args, kw| {
        let tag = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let mut attrib = Vec::new();
        if let Some(&av) = args.get(1)
            && !av.is_none()
        {
            for (k, v) in extract_ns_dict(av) {
                attrib.push((k, v));
            }
        }
        for (k, v) in kw {
            attrib.push((k.clone(), fmt::py_str(*v)));
        }
        let node = Arc::new(Mutex::new(XmlElemInner {
            tag,
            attrib,
            text: None,
            tail: None,
            children: Vec::new(),
        }));
        make_xml_elem_obj(node)
    });

    let subelem_ctor = make_fn("SubElement", |args, kw| {
        if args.len() < 2 {
            return raise_exc("TypeError", "SubElement() requires (parent, tag)");
        }
        let Some(parent) = extract_payload::<XmlNode>(args[0]) else {
            return raise_exc("TypeError", "expected an Element");
        };
        let tag = fmt::py_str(args[1]);
        let mut attrib = Vec::new();
        if let Some(&av) = args.get(2)
            && !av.is_none()
        {
            for (k, v) in extract_ns_dict(av) {
                attrib.push((k, v));
            }
        }
        for (k, v) in kw {
            attrib.push((k.clone(), fmt::py_str(*v)));
        }
        let child = Arc::new(Mutex::new(XmlElemInner {
            tag,
            attrib,
            text: None,
            tail: None,
            children: Vec::new(),
        }));
        if let Ok(mut g) = parent.lock() {
            g.children.push(Arc::clone(&child));
        }
        make_xml_elem_obj(child)
    });

    let fromstring_fn = make_fn("fromstring", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc(
                "TypeError",
                "fromstring() requires a text or bytes argument",
            );
        };
        let src = as_bytes_exact(v)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_else(|| fmt::py_str(v));
        match xml_parse_str(&src) {
            Ok(root) => make_xml_elem_obj(root),
            Err(e) => raise_exc("ParseError", e),
        }
    });

    let tostring_fn = make_fn("tostring", |args, kw| {
        let Some(node) = args.first().and_then(|&v| extract_payload::<XmlNode>(v)) else {
            return raise_exc("TypeError", "tostring() requires an Element");
        };
        let encoding = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "encoding"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str)
            .unwrap_or_else(|| "us-ascii".to_owned());
        let xml = xml_tostring(&node);
        if encoding.eq_ignore_ascii_case("unicode") {
            py_str_val(xml)
        } else {
            py_bytes_val(xml.into_bytes())
        }
    });

    let parse_fn = make_fn("parse", |args, _| {
        let Some(&src_v) = args.first() else {
            return raise_exc("TypeError", "parse() requires a source path or file object");
        };
        let src = if let Some(path) = as_str_exact(src_v) {
            match std::fs::read_to_string(&path) {
                Ok(s) => s,
                Err(e) => return raise_exc("OSError", e.to_string()),
            }
        } else {
            let rm = ops::py_getattr(src_v, "read");
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let raw = ops::call_value(rm, &[], &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            as_bytes_exact(raw)
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .unwrap_or_else(|| fmt::py_str(raw))
        };
        match xml_parse_str(&src) {
            Ok(root) => make_element_tree_obj(Some(root)),
            Err(e) => raise_exc("ParseError", e),
        }
    });

    let et_ctor = make_fn("ElementTree", |args, _| {
        let root = args
            .first()
            .and_then(|&v| extract_payload::<XmlNode>(v))
            .map(|n| Arc::clone(&*n));
        make_element_tree_obj(root)
    });

    let reg_ns = make_fn("register_namespace", |args, _| {
        if args.len() >= 2 {
            let prefix = fmt::py_str(args[0]);
            let uri = fmt::py_str(args[1]);
            if let Ok(mut g) = xml_ns_registry().lock() {
                g.insert(uri, prefix);
            }
        }
        PyVal::NONE
    });

    make_module(
        "xml.etree.ElementTree",
        vec![
            ("ParseError".to_owned(), parse_err),
            ("Element".to_owned(), elem_ctor),
            ("SubElement".to_owned(), subelem_ctor),
            ("ElementTree".to_owned(), et_ctor),
            ("fromstring".to_owned(), fromstring_fn),
            ("XML".to_owned(), fromstring_fn),
            ("tostring".to_owned(), tostring_fn),
            ("parse".to_owned(), parse_fn),
            ("register_namespace".to_owned(), reg_ns),
        ],
    )
}

// =========================================================================
// `email`, `email.message`, `email.parser`, `email.policy`, `email.utils`
// =========================================================================

#[derive(Clone)]
struct EmailMsgData {
    headers: Vec<(String, String)>,
    body: String,
    parts: Vec<Arc<Mutex<EmailMsgData>>>,
}

type EmailNode = Arc<Mutex<EmailMsgData>>;

fn decode_quoted_printable(input: &str) -> Vec<u8> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'=' {
            if i + 2 < bytes.len() && bytes[i + 1] == b'\r' && bytes[i + 2] == b'\n' {
                i += 3;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
                continue;
            }
            if i + 2 < bytes.len() {
                let h1 = (bytes[i + 1] as char).to_digit(16);
                let h2 = (bytes[i + 2] as char).to_digit(16);
                if let (Some(a), Some(b)) = (h1, h2) {
                    out.push(((a << 4) | b) as u8);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn email_extract_param(header_val: &str, param: &str) -> Option<String> {
    for seg in header_val.split(';').skip(1) {
        if let Some((k, v)) = seg.split_once('=')
            && k.trim().eq_ignore_ascii_case(param)
        {
            return Some(v.trim().trim_matches('"').trim_matches('\'').to_owned());
        }
    }
    None
}

fn parse_email_raw(raw: &str, headersonly: bool, unfold_headers: bool) -> EmailNode {
    let sep = if raw.contains("\r\n\r\n") {
        "\r\n\r\n"
    } else {
        "\n\n"
    };
    let line_ending = if raw.contains("\r\n") { "\r\n" } else { "\n" };
    let (hdr_part, body_part) = match raw.split_once(sep) {
        Some((h, b)) => (h, b),
        None => (raw, ""),
    };
    let mut headers: Vec<(String, String)> = Vec::new();
    for line in hdr_part.split(line_ending) {
        if (line.starts_with(' ') || line.starts_with('\t')) && !headers.is_empty() {
            if let Some(last) = headers.last_mut() {
                if unfold_headers {
                    last.1.push(' ');
                    last.1.push_str(line.trim());
                } else {
                    last.1.push_str(line_ending);
                    last.1.push_str(line);
                }
            }
        } else if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }

    if headersonly {
        return Arc::new(Mutex::new(EmailMsgData {
            headers,
            body: body_part.to_owned(),
            parts: Vec::new(),
        }));
    }

    let norm_body = body_part.replace("\r\n", "\n");
    let ct = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        .map(|(_, v)| v.clone());
    let mut parts = Vec::new();
    let mut final_body = norm_body.clone();
    if let Some(ref ct_val) = ct
        && ct_val.trim().to_ascii_lowercase().starts_with("multipart/")
        && let Some(boundary) = email_extract_param(ct_val, "boundary")
    {
        let delim = format!("--{boundary}");
        let end_delim = format!("--{boundary}--");
        let segments: Vec<&str> = norm_body.split(&delim).collect();
        if segments.len() > 1 {
            final_body.clear();
            for seg in segments.into_iter().skip(1) {
                if seg.starts_with("--") || seg.trim() == end_delim {
                    break;
                }
                let trimmed = seg.strip_prefix('\n').unwrap_or(seg);
                let trimmed = trimmed.strip_suffix('\n').unwrap_or(trimmed);
                parts.push(parse_email_raw(trimmed, false, unfold_headers));
            }
        }
    }
    Arc::new(Mutex::new(EmailMsgData {
        headers,
        body: final_body,
        parts,
    }))
}

fn email_decode_payload_bytes(g: &EmailMsgData) -> Vec<u8> {
    let cte = g
        .headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-transfer-encoding"))
        .map(|(_, v)| v.trim().to_ascii_lowercase())
        .unwrap_or_default();
    match cte.as_str() {
        "base64" => {
            let compact: String = g
                .body
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect();
            b64_dec(compact.as_bytes()).unwrap_or_else(|_| g.body.as_bytes().to_vec())
        }
        "quoted-printable" => decode_quoted_printable(&g.body),
        _ => g.body.as_bytes().to_vec(),
    }
}

fn make_email_msg_obj(node: EmailNode) -> PyVal {
    let n1 = Arc::clone(&node);
    let getitem = make_fn("__getitem__", move |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        n1.lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&key))
                    .map(|(_, v)| py_str_val(v.clone()))
            })
            .unwrap_or(PyVal::NONE)
    });

    let n2 = Arc::clone(&node);
    let setitem = make_fn("__setitem__", move |args, _| {
        if args.len() >= 2
            && let Ok(mut g) = n2.lock()
        {
            g.headers.push((fmt::py_str(args[0]), fmt::py_str(args[1])));
        }
        PyVal::NONE
    });

    let n3 = Arc::clone(&node);
    let contains = make_fn("__contains__", move |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let has = n3
            .lock()
            .ok()
            .is_some_and(|g| g.headers.iter().any(|(k, _)| k.eq_ignore_ascii_case(&key)));
        PyVal::from_bool(has)
    });

    let n4 = Arc::clone(&node);
    let get_fn = make_fn("get", move |args, kw| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "failobj"))
            .unwrap_or(PyVal::NONE);
        n4.lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&key))
                    .map(|(_, v)| py_str_val(v.clone()))
            })
            .unwrap_or(default)
    });

    let n5 = Arc::clone(&node);
    let get_all = make_fn("get_all", move |args, kw| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "failobj"))
            .unwrap_or(PyVal::NONE);
        let vals: Vec<PyVal> = n5
            .lock()
            .ok()
            .map(|g| {
                g.headers
                    .iter()
                    .filter(|(k, _)| k.eq_ignore_ascii_case(&key))
                    .map(|(_, v)| py_str_val(v.clone()))
                    .collect()
            })
            .unwrap_or_default();
        if vals.is_empty() {
            default
        } else {
            py_list_val(vals)
        }
    });

    let n6 = Arc::clone(&node);
    let items_fn = make_fn("items", move |_, _| {
        let ps = n6
            .lock()
            .ok()
            .map(|g| {
                g.headers
                    .iter()
                    .map(|(k, v)| py_tuple_val(vec![py_str_val(k.clone()), py_str_val(v.clone())]))
                    .collect()
            })
            .unwrap_or_default();
        py_list_val(ps)
    });

    let n7 = Arc::clone(&node);
    let is_mp = make_fn("is_multipart", move |_, _| {
        let b = n7.lock().ok().is_some_and(|g| {
            !g.parts.is_empty()
                || g.headers.iter().any(|(k, v)| {
                    k.eq_ignore_ascii_case("content-type")
                        && v.trim().to_ascii_lowercase().starts_with("multipart/")
                })
        });
        PyVal::from_bool(b)
    });

    let n8 = Arc::clone(&node);
    let get_ct = make_fn("get_content_type", move |_, _| {
        let ct = n8
            .lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                    .map(|(_, v)| {
                        v.split(';')
                            .next()
                            .unwrap_or("text/plain")
                            .trim()
                            .to_ascii_lowercase()
                    })
            })
            .unwrap_or_else(|| "text/plain".to_owned());
        py_str_val(ct)
    });

    let n9 = Arc::clone(&node);
    let get_maintype = make_fn("get_content_maintype", move |_, _| {
        let ct = n9
            .lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                    .map(|(_, v)| {
                        v.split(';')
                            .next()
                            .unwrap_or("text/plain")
                            .trim()
                            .to_ascii_lowercase()
                    })
            })
            .unwrap_or_else(|| "text/plain".to_owned());
        py_str_val(ct.split('/').next().unwrap_or("text"))
    });

    let n10 = Arc::clone(&node);
    let get_subtype = make_fn("get_content_subtype", move |_, _| {
        let ct = n10
            .lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                    .map(|(_, v)| {
                        v.split(';')
                            .next()
                            .unwrap_or("text/plain")
                            .trim()
                            .to_ascii_lowercase()
                    })
            })
            .unwrap_or_else(|| "text/plain".to_owned());
        py_str_val(ct.split('/').nth(1).unwrap_or("plain"))
    });

    let n11 = Arc::clone(&node);
    let get_charset = make_fn("get_content_charset", move |args, kw| {
        let default = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "failobj"))
            .unwrap_or(PyVal::NONE);
        n11.lock()
            .ok()
            .and_then(|g| {
                g.headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                    .and_then(|(_, v)| email_extract_param(v, "charset"))
                    .map(|c| py_str_val(c.to_ascii_lowercase()))
            })
            .unwrap_or(default)
    });

    let n12 = Arc::clone(&node);
    let get_payload = make_fn("get_payload", move |args, kw| {
        let idx = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "i"))
            .and_then(|v| if v.is_none() { None } else { as_i64(v) });
        let decode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "decode"))
            .is_some_and(ops::py_truthy);
        let Ok(g) = n12.lock() else {
            return PyVal::NONE;
        };
        if !g.parts.is_empty() {
            if decode {
                return PyVal::NONE;
            }
            if let Some(i) = idx {
                let r = if i < 0 { g.parts.len() as i64 + i } else { i };
                if r >= 0 && (r as usize) < g.parts.len() {
                    return make_email_msg_obj(Arc::clone(&g.parts[r as usize]));
                }
                return raise_exc("IndexError", "list index out of range");
            }
            return py_list_val(g.parts.iter().cloned().map(make_email_msg_obj).collect());
        }
        if decode {
            py_bytes_val(email_decode_payload_bytes(&g))
        } else {
            py_str_val(g.body.clone())
        }
    });

    let n13 = Arc::clone(&node);
    let get_content = make_fn("get_content", move |_, _| {
        let Ok(g) = n13.lock() else {
            return py_str_val("");
        };
        let bytes = email_decode_payload_bytes(&g);
        let is_text = g
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            .is_none_or(|(_, v)| v.trim().to_ascii_lowercase().starts_with("text/"));
        if is_text {
            py_str_val(String::from_utf8_lossy(&bytes).into_owned())
        } else {
            py_bytes_val(bytes)
        }
    });

    let n14 = Arc::clone(&node);
    let walk_fn = make_fn("walk", move |_, _| {
        fn collect_walk(n: &EmailNode, out: &mut Vec<PyVal>) {
            out.push(make_email_msg_obj(Arc::clone(n)));
            let kids = n.lock().ok().map(|g| g.parts.clone()).unwrap_or_default();
            for k in &kids {
                collect_walk(k, out);
            }
        }
        let mut out = Vec::new();
        collect_walk(&n14, &mut out);
        ops::py_get_iter(py_list_val(out))
    });

    let n15 = Arc::clone(&node);
    let set_content = make_fn("set_content", move |args, kw| {
        let content = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let subtype = kw_get(kw, "subtype").map_or_else(|| "plain".to_owned(), fmt::py_str);
        if let Ok(mut g) = n15.lock() {
            g.headers
                .retain(|(k, _)| !k.eq_ignore_ascii_case("content-type"));
            g.headers.push((
                "Content-Type".to_owned(),
                format!("text/{subtype}; charset=\"utf-8\""),
            ));
            g.body = content;
        }
        PyVal::NONE
    });

    let n16 = Arc::clone(&node);
    let as_string = make_fn("as_string", move |_, _| {
        let Ok(g) = n16.lock() else {
            return py_str_val("");
        };
        let mut out = String::new();
        for (k, v) in &g.headers {
            out.push_str(&format!("{k}: {v}\n"));
        }
        out.push('\n');
        out.push_str(&g.body);
        py_str_val(out)
    });

    make_native_obj_with(
        "EmailMessage",
        vec![
            ("__getitem__".to_owned(), getitem),
            ("__setitem__".to_owned(), setitem),
            ("__contains__".to_owned(), contains),
            ("get".to_owned(), get_fn),
            ("get_all".to_owned(), get_all),
            ("items".to_owned(), items_fn),
            ("is_multipart".to_owned(), is_mp),
            ("get_content_type".to_owned(), get_ct),
            ("get_content_maintype".to_owned(), get_maintype),
            ("get_content_subtype".to_owned(), get_subtype),
            ("get_content_charset".to_owned(), get_charset),
            ("get_payload".to_owned(), get_payload),
            ("get_content".to_owned(), get_content),
            ("walk".to_owned(), walk_fn),
            ("set_content".to_owned(), set_content),
            ("as_string".to_owned(), as_string),
            ("__str__".to_owned(), as_string),
        ],
        node,
    )
}

fn policy_unfolds(kw: &[(String, PyVal)]) -> bool {
    if let Some(pol) = kw_get(kw, "policy") {
        let u = ops::py_getattr(pol, "utf8");
        if ops::has_exc() {
            ops::clear_exc();
            return false;
        }
        return ops::py_truthy(u);
    }
    false
}

pub(crate) fn build_email_module() -> PyVal {
    let mfs = make_fn("message_from_string", |args, kw| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        make_email_msg_obj(parse_email_raw(&s, false, policy_unfolds(kw)))
    });
    let mfb = make_fn("message_from_bytes", |args, kw| {
        let s = args
            .first()
            .and_then(|&v| as_bytes_exact(v))
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        make_email_msg_obj(parse_email_raw(&s, false, policy_unfolds(kw)))
    });
    make_module(
        "email",
        vec![
            ("message_from_string".to_owned(), mfs),
            ("message_from_bytes".to_owned(), mfb),
            ("__path__".to_owned(), py_list_val(Vec::new())),
        ],
    )
}

pub(crate) fn build_email_message_module() -> PyVal {
    let ctor = make_fn("EmailMessage", |_, _| {
        make_email_msg_obj(Arc::new(Mutex::new(EmailMsgData {
            headers: Vec::new(),
            body: String::new(),
            parts: Vec::new(),
        })))
    });
    make_module(
        "email.message",
        vec![
            ("EmailMessage".to_owned(), ctor),
            ("Message".to_owned(), ctor),
        ],
    )
}

pub(crate) fn build_email_parser_module() -> PyVal {
    let mk_parser = |headersonly: bool, is_bytes: bool| {
        make_fn("Parser", move |_, ctor_kw| {
            let unfold = policy_unfolds(ctor_kw);
            let parsestr = make_fn("parsestr", move |args, kw| {
                let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
                let ho = args
                    .get(1)
                    .copied()
                    .or_else(|| kw_get(kw, "headersonly"))
                    .map_or(headersonly, ops::py_truthy);
                make_email_msg_obj(parse_email_raw(&s, ho, unfold))
            });
            let parsebytes = make_fn("parsebytes", move |args, kw| {
                let s = args
                    .first()
                    .and_then(|&v| as_bytes_exact(v))
                    .map(|b| String::from_utf8_lossy(&b).into_owned())
                    .unwrap_or_default();
                let ho = args
                    .get(1)
                    .copied()
                    .or_else(|| kw_get(kw, "headersonly"))
                    .map_or(headersonly, ops::py_truthy);
                make_email_msg_obj(parse_email_raw(&s, ho, unfold))
            });
            let mut attrs = vec![
                ("parsestr".to_owned(), parsestr),
                ("parsebytes".to_owned(), parsebytes),
            ];
            let parse_fp = make_fn("parse", move |args, _| {
                let Some(&fp) = args.first() else {
                    return raise_exc("TypeError", "parse() requires a file object");
                };
                let rm = ops::py_getattr(fp, "read");
                let raw = ops::call_value(rm, &[], &[]);
                let s = as_bytes_exact(raw)
                    .map(|b| String::from_utf8_lossy(&b).into_owned())
                    .unwrap_or_else(|| fmt::py_str(raw));
                make_email_msg_obj(parse_email_raw(&s, headersonly, unfold))
            });
            attrs.push(("parse".to_owned(), parse_fp));
            make_native_obj(if is_bytes { "BytesParser" } else { "Parser" }, attrs)
        })
    };
    make_module(
        "email.parser",
        vec![
            ("Parser".to_owned(), mk_parser(false, false)),
            ("HeaderParser".to_owned(), mk_parser(true, false)),
            ("BytesParser".to_owned(), mk_parser(false, true)),
            ("BytesHeaderParser".to_owned(), mk_parser(true, true)),
        ],
    )
}

pub(crate) fn build_email_policy_module() -> PyVal {
    let default_pol = make_native_obj("EmailPolicy", vec![("utf8".to_owned(), PyVal::TRUE)]);
    let compat_pol = make_native_obj("Compat32", vec![("utf8".to_owned(), PyVal::FALSE)]);
    make_module(
        "email.policy",
        vec![
            ("default".to_owned(), default_pol),
            ("compat32".to_owned(), compat_pol),
        ],
    )
}

pub(crate) fn build_email_utils_module() -> PyVal {
    let parseaddr = make_fn("parseaddr", |args, _| {
        let raw = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let trimmed = raw.trim();
        let (name, addr) = if let Some(lt) = trimmed.find('<')
            && let Some(gt) = trimmed[lt..].find('>')
        {
            let n = trimmed[..lt].trim().trim_matches('"').to_owned();
            let a = trimmed[lt + 1..lt + gt].trim().to_owned();
            (n, a)
        } else {
            (String::new(), trimmed.to_owned())
        };
        py_tuple_val(vec![py_str_val(name), py_str_val(addr)])
    });

    let formataddr = make_fn("formataddr", |args, _| {
        let Some(&pair) = args.first() else {
            return py_str_val("");
        };
        let items = collect_seq(pair);
        if items.len() != 2 {
            return raise_exc(
                "ValueError",
                "formataddr requires a (name, address) 2-tuple",
            );
        }
        let name = fmt::py_str(items[0]);
        let addr = fmt::py_str(items[1]);
        if name.is_empty() {
            py_str_val(addr)
        } else {
            py_str_val(format!("{name} <{addr}>"))
        }
    });

    let make_msgid = make_fn("make_msgid", |args, _| {
        let idstring = args
            .first()
            .filter(|v| !v.is_none())
            .map(|&v| format!(".{}", fmt::py_str(v)))
            .unwrap_or_default();
        let domain = args
            .get(1)
            .filter(|v| !v.is_none())
            .map_or_else(|| "localhost".to_owned(), |&v| fmt::py_str(v));
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_micros());
        let rnd = csprng_u64().unwrap_or(0);
        py_str_val(format!("<{ts}.{rnd}{idstring}@{domain}>"))
    });

    make_module(
        "email.utils",
        vec![
            ("parseaddr".to_owned(), parseaddr),
            ("formataddr".to_owned(), formataddr),
            ("make_msgid".to_owned(), make_msgid),
        ],
    )
}
