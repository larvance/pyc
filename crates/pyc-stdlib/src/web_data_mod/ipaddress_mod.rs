//! IPv4/IPv6 addresses, networks, and interfaces (`ipaddress`).

#[allow(unused_imports)]
use super::*;

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(super) enum IpAddrVal {
    V4(u32),
    V6(u128),
}

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(super) enum IpNetVal {
    V4 { net: u32, prefix: u8 },
    V6 { net: u128, prefix: u8 },
}

pub(super) fn parse_ipv4(s: &str) -> Result<u32, String> {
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

pub(super) fn format_ipv4(v: u32) -> String {
    let b = v.to_be_bytes();
    format!("{}.{}.{}.{}", b[0], b[1], b[2], b[3])
}

pub(super) fn parse_ipv6(s: &str) -> Result<u128, String> {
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

pub(super) fn format_ipv6_compressed(v: u128) -> String {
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

pub(super) fn format_ipv6_exploded(v: u128) -> String {
    let mut parts = Vec::with_capacity(8);
    for i in 0..8 {
        let h = ((v >> (112 - i * 16)) & 0xffff) as u16;
        parts.push(format!("{h:04x}"));
    }
    parts.join(":")
}

pub(super) fn ipv4_mask(prefix: u8) -> u32 {
    if prefix == 0 {
        0
    } else {
        !0u32 << (32 - prefix)
    }
}

pub(super) fn ipv6_mask(prefix: u8) -> u128 {
    if prefix == 0 {
        0
    } else {
        !0u128 << (128 - prefix)
    }
}

pub(super) fn ipv4_is_private(v: u32) -> bool {
    let b = v.to_be_bytes();
    b[0] == 10
        || (b[0] == 172 && (16..=31).contains(&b[1]))
        || (b[0] == 192 && b[1] == 168)
        || b[0] == 127
        || (b[0] == 169 && b[1] == 254)
        || v == 0
}

pub(super) fn ipv6_is_private(v: u128) -> bool {
    let top16 = (v >> 112) as u16;
    v == 0 || v == 1 || (top16 & 0xfe00) == 0xfc00 || (top16 & 0xffc0) == 0xfe80
}

pub(super) fn make_ip_addr_obj(addr: IpAddrVal) -> PyVal {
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

pub(super) fn net_contains(net: IpNetVal, addr: IpAddrVal) -> bool {
    match (net, addr) {
        (IpNetVal::V4 { net, prefix }, IpAddrVal::V4(ip)) => (ip & ipv4_mask(prefix)) == net,
        (IpNetVal::V6 { net, prefix }, IpAddrVal::V6(ip)) => (ip & ipv6_mask(prefix)) == net,
        _ => false,
    }
}

pub(super) fn net_bounds(net: IpNetVal) -> (u128, u128, u8, u8) {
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

pub(super) fn make_ip_net_obj(net: IpNetVal) -> PyVal {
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

pub(super) fn parse_v4_net(raw: &str, strict: bool) -> Result<(u32, IpNetVal), String> {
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

pub(super) fn parse_v6_net(raw: &str, strict: bool) -> Result<(u128, IpNetVal), String> {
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

pub(super) fn make_ip_iface_obj(ip: IpAddrVal, net: IpNetVal) -> PyVal {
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
