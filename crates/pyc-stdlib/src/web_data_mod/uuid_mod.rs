//! RFC 4122 and RFC 9562 (`uuid`) module.

#[allow(unused_imports)]
use super::*;

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(super) struct UuidData(pub(super) [u8; 16]);

impl UuidData {
    pub(super) fn from_u128(n: u128) -> Self {
        Self(n.to_be_bytes())
    }

    pub(super) fn as_u128(self) -> u128 {
        u128::from_be_bytes(self.0)
    }

    pub(super) fn parse_hex(raw: &str) -> Result<Self, String> {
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

    pub(super) fn to_canonical_string(self) -> String {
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

    pub(super) fn bytes_le(self) -> [u8; 16] {
        let b = self.0;
        [
            b[3], b[2], b[1], b[0], b[5], b[4], b[7], b[6], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15],
        ]
    }

    pub(super) fn variant_str(self) -> &'static str {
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

    pub(super) fn version(self) -> Option<i64> {
        if (self.0[8] & 0xc0) == 0x80 {
            Some(i64::from((self.0[6] >> 4) & 0x0f))
        } else {
            None
        }
    }

    pub(super) fn fields(self) -> (u32, u16, u16, u8, u8, u64) {
        let b = self.0;
        let time_low = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        let time_mid = u16::from_be_bytes([b[4], b[5]]);
        let time_hi_ver = u16::from_be_bytes([b[6], b[7]]);
        let clock_hi = b[8];
        let clock_lo = b[9];
        let node = u64::from_be_bytes([0, 0, b[10], b[11], b[12], b[13], b[14], b[15]]);
        (time_low, time_mid, time_hi_ver, clock_hi, clock_lo, node)
    }

    pub(super) fn apply_version(mut self, ver: u8) -> Self {
        self.0[6] = (self.0[6] & 0x0f) | ((ver & 0x0f) << 4);
        self.0[8] = (self.0[8] & 0x3f) | 0x80;
        self
    }
}

pub(super) fn make_uuid_obj(u: UuidData) -> PyVal {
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

pub(super) fn uuid_ctor(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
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
