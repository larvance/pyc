//! `base64` and `hashlib` (SHA-1/224/256/384/512, MD5) implementations.

#[allow(unused_imports)]
use super::*;

pub(crate) const B64_STD: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
pub(crate) const B64_URL: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

pub(crate) fn b64_enc(data: &[u8], table: &[u8; 64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(table[((n >> 18) & 63) as usize]);
        out.push(table[((n >> 12) & 63) as usize]);
        out.push(if chunk.len() > 1 {
            table[((n >> 6) & 63) as usize]
        } else {
            b'='
        });
        out.push(if chunk.len() > 2 {
            table[(n & 63) as usize]
        } else {
            b'='
        });
    }
    out
}

pub(crate) fn b64_dec(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut clean = Vec::with_capacity(data.len());
    for &b in data {
        if !b.is_ascii_whitespace() {
            clean.push(b);
        }
    }
    let val_of = |b: u8| -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some(u32::from(b - b'A')),
            b'a'..=b'z' => Some(u32::from(b - b'a' + 26)),
            b'0'..=b'9' => Some(u32::from(b - b'0' + 52)),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::new();
    for chunk in clean.chunks(4) {
        if chunk.len() < 2 {
            return Err("Incorrect padding".to_owned());
        }
        let v0 = val_of(chunk[0]).ok_or_else(|| "Invalid base64 char".to_owned())?;
        let v1 = val_of(chunk[1]).ok_or_else(|| "Invalid base64 char".to_owned())?;
        out.push(((v0 << 2) | (v1 >> 4)) as u8);
        if chunk.len() > 2 && chunk[2] != b'=' {
            let v2 = val_of(chunk[2]).ok_or_else(|| "Invalid base64 char".to_owned())?;
            out.push((((v1 & 0xF) << 4) | (v2 >> 2)) as u8);
            if chunk.len() > 3 && chunk[3] != b'=' {
                let v3 = val_of(chunk[3]).ok_or_else(|| "Invalid base64 char".to_owned())?;
                out.push((((v2 & 0x3) << 6) | v3) as u8);
            }
        }
    }
    Ok(out)
}

pub(crate) fn build_base64_module() -> PyVal {
    let b64encode = make_fn("b64encode", |a, _| {
        let Some(b) = a.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "bytes required");
        };
        py_bytes_val(b64_enc(&b, B64_STD))
    });
    let b64decode = make_fn("b64decode", |a, _| {
        let Some(&v) = a.first() else {
            return raise_exc("TypeError", "missing argument");
        };
        let raw = as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes());
        match b64_dec(&raw) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("ValueError", e),
        }
    });
    let url_enc = make_fn("urlsafe_b64encode", |a, _| {
        let Some(b) = a.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "bytes required");
        };
        py_bytes_val(b64_enc(&b, B64_URL))
    });
    make_module(
        "base64",
        vec![
            ("b64encode".to_owned(), b64encode),
            ("b64decode".to_owned(), b64decode),
            ("urlsafe_b64encode".to_owned(), url_enc),
            ("urlsafe_b64decode".to_owned(), b64decode),
        ],
    )
}

// =========================================================================
// hashlib (pure-safe FIPS-180 SHA-256, SHA-1, MD5)
// =========================================================================

pub(crate) fn sha256_bytes(data: &[u8]) -> Vec<u8> {
    sha256_core(
        data,
        [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ],
        32,
    )
}

pub(crate) fn sha224_bytes(data: &[u8]) -> Vec<u8> {
    sha256_core(
        data,
        [
            0xc1059ed8, 0x367cd507, 0x3070dd17, 0xf70e5939, 0xffc00b31, 0x68581511, 0x64f98fa7,
            0xbefa4fa4,
        ],
        28,
    )
}

pub(super) fn sha256_core(data: &[u8], mut h: [u32; 8], out_len: usize) -> Vec<u8> {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = Vec::with_capacity(32);
    for word in h {
        out.extend_from_slice(&word.to_be_bytes());
    }
    out.truncate(out_len);
    out
}

pub(crate) fn sha512_bytes(data: &[u8]) -> Vec<u8> {
    sha512_core(
        data,
        [
            0x6a09e667f3bcc908,
            0xbb67ae8584caa73b,
            0x3c6ef372fe94f82b,
            0xa54ff53a5f1d36f1,
            0x510e527fade682d1,
            0x9b05688c2b3e6c1f,
            0x1f83d9abfb41bd6b,
            0x5be0cd19137e2179,
        ],
        64,
    )
}

pub(crate) fn sha384_bytes(data: &[u8]) -> Vec<u8> {
    sha512_core(
        data,
        [
            0xcbbb9d5dc1059ed8,
            0x629a292a367cd507,
            0x9159015a3070dd17,
            0x152fecd8f70e5939,
            0x67332667ffc00b31,
            0x8eb44a8768581511,
            0xdb0c2e0d64f98fa7,
            0x47b5481dbefa4fa4,
        ],
        48,
    )
}

pub(super) fn sha512_core(data: &[u8], mut h: [u64; 8], out_len: usize) -> Vec<u8> {
    const K: [u64; 80] = [
        0x428a2f98d728ae22,
        0x7137449123ef65cd,
        0xb5c0fbcfec4d3b2f,
        0xe9b5dba58189dbbc,
        0x3956c25bf348b538,
        0x59f111f1b605d019,
        0x923f82a4af194f9b,
        0xab1c5ed5da6d8118,
        0xd807aa98a3030242,
        0x12835b0145706fbe,
        0x243185be4ee4b28c,
        0x550c7dc3d5ffb4e2,
        0x72be5d74f27b896f,
        0x80deb1fe3b1696b1,
        0x9bdc06a725c71235,
        0xc19bf174cf692694,
        0xe49b69c19ef14ad2,
        0xefbe4786384f25e3,
        0x0fc19dc68b8cd5b5,
        0x240ca1cc77ac9c65,
        0x2de92c6f592b0275,
        0x4a7484aa6ea6e483,
        0x5cb0a9dcbd41fbd4,
        0x76f988da831153b5,
        0x983e5152ee66dfab,
        0xa831c66d2db43210,
        0xb00327c898fb213f,
        0xbf597fc7beef0ee4,
        0xc6e00bf33da88fc2,
        0xd5a79147930aa725,
        0x06ca6351e003826f,
        0x142929670a0e6e70,
        0x27b70a8546d22ffc,
        0x2e1b21385c26c926,
        0x4d2c6dfc5ac42aed,
        0x53380d139d95b3df,
        0x650a73548baf63de,
        0x766a0abb3c77b2a8,
        0x81c2c92e47edaee6,
        0x92722c851482353b,
        0xa2bfe8a14cf10364,
        0xa81a664bbc423001,
        0xc24b8b70d0f89791,
        0xc76c51a30654be30,
        0xd192e819d6ef5218,
        0xd69906245565a910,
        0xf40e35855771202a,
        0x106aa07032bbd1b8,
        0x19a4c116b8d2d0c8,
        0x1e376c085141ab53,
        0x2748774cdf8eeb99,
        0x34b0bcb5e19b48a8,
        0x391c0cb3c5c95a63,
        0x4ed8aa4ae3418acb,
        0x5b9cca4f7763e373,
        0x682e6ff3d6b2b8a3,
        0x748f82ee5defb2fc,
        0x78a5636f43172f60,
        0x84c87814a1f0ab72,
        0x8cc702081a6439ec,
        0x90befffa23631e28,
        0xa4506cebde82bde9,
        0xbef9a3f7b2c67915,
        0xc67178f2e372532b,
        0xca273eceea26619c,
        0xd186b8c721c0c207,
        0xeada7dd6cde0eb1e,
        0xf57d4f7fee6ed178,
        0x06f067aa72176fba,
        0x0a637dc5a2c898a6,
        0x113f9804bef90dae,
        0x1b710b35131c471b,
        0x28db77f523047d84,
        0x32caab7b40c72493,
        0x3c9ebe0a15c9bebc,
        0x431d67c49c100d4c,
        0x4cc5d4becb3e42b6,
        0x597f299cfc657e2a,
        0x5fcb6fab3ad6faec,
        0x6c44198c4a475817,
    ];
    let bit_len = (data.len() as u128) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 128 != 112 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<128>().0 {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                block[8 * i],
                block[8 * i + 1],
                block[8 * i + 2],
                block[8 * i + 3],
                block[8 * i + 4],
                block[8 * i + 5],
                block[8 * i + 6],
                block[8 * i + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = Vec::with_capacity(64);
    for word in h {
        out.extend_from_slice(&word.to_be_bytes());
    }
    out.truncate(out_len);
    out
}

pub(crate) fn sha1_bytes(data: &[u8]) -> Vec<u8> {
    let mut h: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a827999u32),
                20..=39 => (b ^ c ^ d, 0x6ed9eba1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdcu32),
                _ => (b ^ c ^ d, 0xca62c1d6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = Vec::with_capacity(20);
    for word in h {
        out.extend_from_slice(&word.to_be_bytes());
    }
    out
}

pub(crate) fn md5_bytes(data: &[u8]) -> Vec<u8> {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let f = f.wrapping_add(a).wrapping_add(K[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(S[i]));
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = Vec::with_capacity(16);
    for w in [a0, b0, c0, d0] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub(crate) fn compute_hash_bytes(algo: &str, data: &[u8]) -> Option<(Vec<u8>, usize)> {
    match algo.to_ascii_lowercase().replace('-', "").as_str() {
        "md5" => Some((md5_bytes(data), 64)),
        "sha1" => Some((sha1_bytes(data), 64)),
        "sha224" => Some((sha224_bytes(data), 64)),
        "sha256" => Some((sha256_bytes(data), 64)),
        "sha384" => Some((sha384_bytes(data), 128)),
        "sha512" => Some((sha512_bytes(data), 128)),
        _ => None,
    }
}

pub(super) fn make_hash_obj(algo: &'static str, init: Vec<u8>) -> PyVal {
    let buf = Arc::new(Mutex::new(init));
    let digest_fn_raw = |a: &str, data: &[u8]| -> Vec<u8> {
        compute_hash_bytes(a, data)
            .map(|(d, _)| d)
            .unwrap_or_else(|| sha256_bytes(data))
    };
    let b1 = Arc::clone(&buf);
    let update = make_fn("update", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "Strings must be encoded before hashing");
        };
        if let Ok(mut g) = b1.lock() {
            g.extend_from_slice(&data);
        }
        PyVal::NONE
    });
    let b2 = Arc::clone(&buf);
    let digest = make_fn("digest", move |_, _| {
        let data = b2.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        py_bytes_val(digest_fn_raw(algo, &data))
    });
    let b3 = Arc::clone(&buf);
    let hexdigest = make_fn("hexdigest", move |_, _| {
        let data = b3.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        let d = digest_fn_raw(algo, &data);
        let mut s = String::with_capacity(d.len() * 2);
        for byte in d {
            let _ = write!(s, "{byte:02x}");
        }
        py_str_val(s)
    });
    let b4 = Arc::clone(&buf);
    let copy_fn = make_fn("copy", move |_, _| {
        let data = b4.lock().map_or_else(|_| Vec::new(), |g| g.clone());
        make_hash_obj(algo, data)
    });
    let (dsize, bsize) = match algo {
        "md5" => (16, 64),
        "sha1" => (20, 64),
        "sha224" => (28, 64),
        "sha384" => (48, 128),
        "sha512" => (64, 128),
        _ => (32, 64),
    };
    make_native_obj(
        "HASH",
        vec![
            ("name".to_owned(), py_str_val(algo)),
            ("digest_size".to_owned(), py_int_val(dsize)),
            ("block_size".to_owned(), py_int_val(bsize)),
            ("update".to_owned(), update),
            ("digest".to_owned(), digest),
            ("hexdigest".to_owned(), hexdigest),
            ("copy".to_owned(), copy_fn),
        ],
    )
}

pub(crate) fn build_hashlib_module(name: &str) -> PyVal {
    let ctor = |algo: &'static str| {
        make_fn(algo, move |args, _| {
            let init = match args.first() {
                None => Vec::new(),
                Some(&v) => match as_bytes_exact(v) {
                    Some(b) => b,
                    None => {
                        return raise_exc("TypeError", "Strings must be encoded before hashing");
                    }
                },
            };
            make_hash_obj(algo, init)
        })
    };
    let new_fn = make_fn("new", |args, _| {
        let algo = args
            .first()
            .map_or_else(String::new, |&v| fmt::py_str(v))
            .to_lowercase()
            .replace('-', "");
        let init = args
            .get(1)
            .and_then(|&v| as_bytes_exact(v))
            .unwrap_or_default();
        match algo.as_str() {
            "md5" => make_hash_obj("md5", init),
            "sha1" => make_hash_obj("sha1", init),
            "sha224" => make_hash_obj("sha224", init),
            "sha256" => make_hash_obj("sha256", init),
            "sha384" => make_hash_obj("sha384", init),
            "sha512" => make_hash_obj("sha512", init),
            _ => raise_exc("ValueError", format!("unsupported hash type {algo}")),
        }
    });
    make_module(
        name,
        vec![
            ("md5".to_owned(), ctor("md5")),
            ("sha1".to_owned(), ctor("sha1")),
            ("sha224".to_owned(), ctor("sha224")),
            ("sha256".to_owned(), ctor("sha256")),
            ("sha384".to_owned(), ctor("sha384")),
            ("sha512".to_owned(), ctor("sha512")),
            ("new".to_owned(), new_fn),
        ],
    )
}

// =========================================================================
// random (deterministic seeded splitmix64/xoshiro PRNG)
// =========================================================================
