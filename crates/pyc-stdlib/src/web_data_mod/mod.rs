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

mod email_mod;
mod html_mod;
mod ipaddress_mod;
mod uuid_mod;
mod xml_parse;
mod xml_tree;

#[allow(unused_imports)]
use email_mod::*;
pub(crate) use email_mod::{
    build_email_message_module, build_email_module, build_email_parser_module,
    build_email_policy_module, build_email_utils_module,
};
#[allow(unused_imports)]
use html_mod::*;
pub(crate) use html_mod::{
    build_html_entities_module, build_html_module, build_html_parser_module,
};
pub(crate) use ipaddress_mod::build_ipaddress_module;
#[allow(unused_imports)]
use ipaddress_mod::*;
pub(crate) use uuid_mod::build_uuid_module;
#[allow(unused_imports)]
use uuid_mod::*;
#[allow(unused_imports)]
use xml_parse::*;
#[allow(unused_imports)]
use xml_tree::*;
pub(crate) use xml_tree::{build_xml_etree_module, build_xml_pkg_module};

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
