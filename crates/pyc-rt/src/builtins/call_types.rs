//! Core value, formatting, conversion, and type-checking built-in functions.

#[allow(unused_imports)]
use super::*;

pub(super) fn call_builtin_types(id: BuiltinId, args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    match id {
        BuiltinId::Print => {
            let mut sep = " ".to_owned();
            let mut end = "\n".to_owned();
            let mut flush = false;
            let mut file_obj: Option<PyVal> = None;
            for (k, v) in kw {
                if k == "sep" && !v.is_none() {
                    sep = fmt::py_str(*v);
                } else if k == "end" && !v.is_none() {
                    end = fmt::py_str(*v);
                } else if k == "flush" {
                    flush = ops::py_truthy(*v);
                } else if k == "file" && !v.is_none() {
                    file_obj = Some(*v);
                }
            }
            let mut out = String::new();
            for (i, &arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(&sep);
                }
                out.push_str(&fmt::py_str(arg));
                if ops::has_exc() {
                    return PyVal::NONE;
                }
            }
            out.push_str(&end);
            let unbuf = with_rt(|rt| rt.unbuffered);
            let target_file = file_obj.or_else(|| {
                let sys_mod = with_rt(|rt| rt.modules.get("sys").copied())?;
                let sys_id = sys_mod.as_obj()?;
                let stdout_val = crate::arena::with_obj(sys_id, |o| match o {
                    PyObject::Module { attrs, .. } => attrs.get("stdout"),
                    _ => None,
                })
                .flatten()?;
                // Fast-path default `sys.stdout` (NativeObj "TextIOWrapper" with unit payload)
                // directly to `std::io::stdout()` without extra Python call overhead.
                let is_default_stdout = stdout_val
                    .as_obj()
                    .and_then(|oid| {
                        crate::arena::with_obj(oid, |o| match o {
                            PyObject::NativeObj {
                                type_name, payload, ..
                            } => type_name == "TextIOWrapper" && payload.0.is::<()>(),
                            _ => false,
                        })
                    })
                    .unwrap_or(false);
                if is_default_stdout {
                    None
                } else {
                    Some(stdout_val)
                }
            });
            if let Some(fobj) = target_file {
                let write_fn = ops::py_getattr(fobj, "write");
                if !ops::has_exc() {
                    let s_val = crate::heap::make_str(out);
                    let _ = ops::call_value(write_fn, &[s_val], &[]);
                }
                if (flush || unbuf) && !ops::has_exc() {
                    let flush_fn = ops::py_getattr(fobj, "flush");
                    if !ops::has_exc() {
                        let _ = ops::call_value(flush_fn, &[], &[]);
                    }
                }
            } else {
                let mut stdout = std::io::stdout().lock();
                let _ = stdout.write_all(out.as_bytes());
                if flush || unbuf {
                    let _ = stdout.flush();
                }
            }
            PyVal::NONE
        }
        BuiltinId::Len => {
            let Some(&v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "len() takes exactly one argument");
            };
            match ops::py_len(v) {
                Some(n) => crate::heap::make_int(n),
                None if ops::has_exc() => PyVal::NONE,
                None => crate::heap::raise_msg("TypeError", "object has no len()"),
            }
        }
        BuiltinId::Range => {
            let (start, stop, step) = match args.len() {
                1 => (0, crate::heap::as_i64(args[0]), Some(1)),
                2 => (
                    crate::heap::as_i64(args[0]).unwrap_or(0),
                    crate::heap::as_i64(args[1]),
                    Some(1),
                ),
                3 => (
                    crate::heap::as_i64(args[0]).unwrap_or(0),
                    crate::heap::as_i64(args[1]),
                    crate::heap::as_i64(args[2]),
                ),
                _ => {
                    return crate::heap::raise_msg("TypeError", "range expected 1 to 3 arguments");
                }
            };
            let (Some(stop), Some(step)) = (stop, step) else {
                return crate::heap::raise_msg("TypeError", "range() arguments must be ints");
            };
            if step == 0 {
                return crate::heap::raise_msg("ValueError", "range() arg 3 must not be zero");
            }
            crate::heap::alloc(PyObject::Range { start, stop, step })
        }
        BuiltinId::Abs => {
            let Some(&v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "abs() takes one argument");
            };
            let dunder = (|| {
                if let Some(oid) = v.as_obj()
                    && let Some(PyObject::Instance(inst)) = &crate::arena::snap(oid)
                {
                    return crate::heap::class_lookup_arena(inst.class, "__abs__");
                }
                None
            })();
            if let Some(m) = dunder {
                return ops::call_value(m, &[v], &[]);
            }
            (|| {
                if let Some(f) = v.as_float() {
                    return PyVal::from_float(f.abs());
                }
                if let Some(bi) = crate::heap::as_bigint(v) {
                    return crate::heap::make_bigint(bi.abs());
                }
                if let Some(oid) = v.as_obj()
                    && let Some(PyObject::Complex(r, i)) = &crate::arena::snap(oid)
                {
                    return PyVal::from_float(r.hypot(*i));
                }
                crate::heap::raise_msg("TypeError", "bad operand type for abs()")
            })()
        }
        BuiltinId::Min | BuiltinId::Max => {
            let is_max = id == BuiltinId::Max;
            let key_fn = kw.iter().find(|(k, _)| k == "key").map(|(_, v)| *v);
            let default_v = kw.iter().find(|(k, _)| k == "default").map(|(_, v)| *v);
            let items = if args.len() == 1 {
                ops::collect_iterable(args[0])
            } else {
                args.to_vec()
            };
            if ops::has_exc() {
                return PyVal::NONE;
            }
            if items.is_empty() {
                if let Some(d) = default_v {
                    return d;
                }
                return crate::heap::raise_msg("ValueError", "arg is an empty sequence");
            }
            let mut best = items[0];
            let mut best_key = match key_fn {
                Some(kf) if !kf.is_none() => ops::call_value(kf, &[best], &[]),
                _ => best,
            };
            for &item in &items[1..] {
                let k = match key_fn {
                    Some(kf) if !kf.is_none() => ops::call_value(kf, &[item], &[]),
                    _ => item,
                };
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                let cmp_v =
                    ops::py_cmp(if is_max { ops::CMP_GT } else { ops::CMP_LT }, k, best_key);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                if ops::py_truthy(cmp_v) {
                    best = item;
                    best_key = k;
                }
            }
            best
        }
        BuiltinId::Sum => {
            let Some(&iter_v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "sum() missing iterable");
            };
            let start = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "start").map(|(_, v)| *v));
            let iter = ops::py_get_iter(iter_v);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            crate::heap::inc_ref(iter);
            let mut acc = match start {
                None => crate::heap::SumAcc::I128(0),
                Some(s) => {
                    if let Some(n) = crate::heap::as_i64(s) {
                        crate::heap::SumAcc::I128(i128::from(n))
                    } else if let Some(f) = s.as_float() {
                        crate::heap::SumAcc::Float(f)
                    } else {
                        crate::heap::inc_ref(s);
                        crate::heap::SumAcc::Dyn(s)
                    }
                }
            };
            let mut steps: u32 = 0;
            crate::heap::frame_enter();
            loop {
                let item = ops::py_iter_next(iter);
                if ops::has_exc() {
                    crate::heap::frame_exit(PyVal::NONE);
                    crate::heap::dec_ref(iter);
                    if let crate::heap::SumAcc::Dyn(v) = acc {
                        crate::heap::dec_ref(v);
                    }
                    return PyVal::NONE;
                }
                if item == PyVal::STOP_ITER {
                    break;
                }
                crate::ffi::sum_acc_add_val(&mut acc, item);
                if ops::has_exc() {
                    crate::heap::frame_exit(PyVal::NONE);
                    crate::heap::dec_ref(iter);
                    if let crate::heap::SumAcc::Dyn(v) = acc {
                        crate::heap::dec_ref(v);
                    }
                    return PyVal::NONE;
                }
                steps = steps.wrapping_add(1);
                if steps & 1023 == 0 {
                    crate::heap::drain_current_temp_frame();
                }
            }
            crate::heap::frame_exit(PyVal::NONE);
            crate::heap::dec_ref(iter);
            crate::ffi::sum_acc_into_pyval(acc)
        }
        BuiltinId::Int => {
            if args.is_empty() {
                return crate::heap::make_int(0);
            }
            let v = args[0];
            let base = args
                .get(1)
                .and_then(|&b| crate::heap::as_i64(b))
                .or_else(|| {
                    kw.iter()
                        .find(|(k, _)| k == "base")
                        .and_then(|(_, b)| crate::heap::as_i64(*b))
                });
            if base.is_none() {
                let dunder = with_rt(|rt| {
                    if let Some(oid) = v.as_obj() {
                        match &crate::arena::snap(oid) {
                            Some(PyObject::Instance(inst)) => {
                                return rt
                                    .class_lookup(inst.class, "__int__")
                                    .or_else(|| rt.class_lookup(inst.class, "__index__"))
                                    .map(|m| (m, true));
                            }
                            Some(PyObject::NativeObj { attrs, .. }) => {
                                return attrs
                                    .iter()
                                    .find(|(k, _)| k == "__int__")
                                    .or_else(|| attrs.iter().find(|(k, _)| k == "__index__"))
                                    .map(|(_, m)| (*m, false));
                            }
                            _ => {}
                        }
                    }
                    None
                });
                if let Some((m, pass_self)) = dunder {
                    return if pass_self {
                        ops::call_value(m, &[v], &[])
                    } else {
                        ops::call_value(m, &[], &[])
                    };
                }
            }
            (|| {
                if let Some(s) = v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) => Some(s.to_owned_string()),
                        _ => None,
                    }))
                    .flatten()
                }) {
                    let trimmed = s.trim().replace('_', "");
                    let radix = match base {
                        None => 10u32,
                        Some(0) => {
                            let body = trimmed.trim_start_matches(['+', '-']);
                            if body.starts_with("0x") || body.starts_with("0X") {
                                16
                            } else if body.starts_with("0b") || body.starts_with("0B") {
                                2
                            } else if body.starts_with("0o") || body.starts_with("0O") {
                                8
                            } else {
                                10
                            }
                        }
                        Some(b) if (2..=36).contains(&b) => b as u32,
                        Some(_) => {
                            return crate::heap::raise_msg(
                                "ValueError",
                                "int() base must be >= 2 and <= 36",
                            );
                        }
                    };
                    let neg = trimmed.starts_with('-');
                    let mut body = trimmed.trim_start_matches(['+', '-']);
                    if (radix == 16 && (body.starts_with("0x") || body.starts_with("0X")))
                        || (radix == 2 && (body.starts_with("0b") || body.starts_with("0B")))
                        || (radix == 8 && (body.starts_with("0o") || body.starts_with("0O")))
                    {
                        body = &body[2..];
                    }
                    return match BigInt::from_str_radix(body, radix) {
                        Ok(bi) => crate::heap::make_bigint(if neg { -bi } else { bi }),
                        Err(_) => crate::heap::raise_msg(
                            "ValueError",
                            format!("invalid literal for int(): '{s}'"),
                        ),
                    };
                }
                if let Some(bi) = crate::heap::as_bigint(v)
                    && !v.is_float()
                {
                    return crate::heap::make_bigint(bi);
                }
                if let Some(f) = v.as_float() {
                    return crate::heap::make_int(f.trunc() as i64);
                }
                crate::heap::raise_msg("TypeError", "int() argument must be a string or number")
            })()
        }
        BuiltinId::Float => {
            if args.is_empty() {
                return PyVal::from_float(0.0);
            }
            let v = args[0];
            (|| {
                if let Some(f) = crate::heap::as_f64(v) {
                    return PyVal::from_float(f);
                }
                if let Some(s) = v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) => Some(s.to_owned_string()),
                        _ => None,
                    }))
                    .flatten()
                }) {
                    let clean = s.trim().replace('_', "");
                    if let Ok(f) = clean.parse::<f64>() {
                        return PyVal::from_float(f);
                    }
                    return crate::heap::raise_msg(
                        "ValueError",
                        format!("could not convert string to float: '{s}'"),
                    );
                }
                crate::heap::raise_msg("TypeError", "float() argument must be a string or number")
            })()
        }
        BuiltinId::Str => {
            let enc_arg = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v));
            let err_arg = args
                .get(2)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v));
            if enc_arg.is_some() || err_arg.is_some() {
                let Some(&obj) = args.first() else {
                    return crate::heap::make_str("");
                };
                let enc = enc_arg.map_or_else(|| "utf-8".to_owned(), fmt::py_str);
                let err = err_arg.map_or_else(|| "strict".to_owned(), fmt::py_str);
                let bytes = obj.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Bytes(b) => Some(b.clone()),
                        _ => None,
                    }))
                    .flatten()
                });
                let Some(bs) = bytes else {
                    return crate::heap::raise_msg(
                        "TypeError",
                        "decoding to str: need a bytes-like object",
                    );
                };
                return match crate::codecs::decode_bytes(&bs, &enc, &err) {
                    Some(ps) => crate::heap::make_pystr(ps),
                    None => PyVal::NONE,
                };
            }
            if let Some(&v) = args.first() {
                let is_str = v.as_obj().is_some_and(|id| {
                    crate::arena::with_obj(id, |o| matches!(o, PyObject::Str(_))).unwrap_or(false)
                });
                if is_str {
                    return v;
                }
                let s = fmt::py_str(v);
                return crate::heap::make_str(s);
            }
            crate::heap::make_str("")
        }
        BuiltinId::Bool => PyVal::from_bool(args.first().copied().is_some_and(ops::py_truthy)),
        BuiltinId::List => {
            let items = match args.first() {
                Some(&v) => ops::collect_iterable(v),
                None => Vec::new(),
            };
            crate::heap::make_list(items)
        }
        BuiltinId::Tuple => {
            let items = match args.first() {
                Some(&v) => ops::collect_iterable(v),
                None => Vec::new(),
            };
            crate::heap::alloc(PyObject::Tuple(items))
        }
        BuiltinId::Dict => {
            let dict = crate::heap::make_dict_empty();
            if let Some(&src) = args.first() {
                let is_dict = src.as_obj().is_some_and(|id| {
                    crate::arena::with_obj(id, |o| matches!(o, PyObject::Dict(_))).unwrap_or(false)
                });
                if is_dict {
                    ops::py_dict_update(dict, src);
                } else {
                    let kf_raw = ops::py_getattr(src, "keys");
                    let keys_fn = if ops::has_exc() {
                        ops::clear_exc();
                        None
                    } else {
                        Some(kf_raw)
                    };
                    if let Some(kf) = keys_fn {
                        let ks_iter = ops::call_value(kf, &[], &[]);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                        let ks = ops::collect_iterable(ks_iter);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                        for k in ks {
                            let v = ops::py_getitem(src, k);
                            if ops::has_exc() {
                                return PyVal::NONE;
                            }
                            ops::py_dict_set(dict, k, v);
                            if ops::has_exc() {
                                return PyVal::NONE;
                            }
                        }
                    } else {
                        let pairs = ops::collect_iterable(src);
                        if ops::has_exc() {
                            return PyVal::NONE;
                        }
                        for p in pairs {
                            let kv = ops::collect_iterable(p);
                            if ops::has_exc() {
                                return PyVal::NONE;
                            }
                            if kv.len() == 2 {
                                ops::py_dict_set(dict, kv[0], kv[1]);
                                if ops::has_exc() {
                                    return PyVal::NONE;
                                }
                            } else {
                                return crate::heap::raise_msg(
                                    "ValueError",
                                    format!(
                                        "dictionary update sequence element has length {}; 2 is required",
                                        kv.len()
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            for (k, v) in kw {
                let ks = crate::heap::make_str(k.clone());
                ops::py_dict_set(dict, ks, *v);
            }
            dict
        }
        BuiltinId::Set => {
            let set = crate::heap::make_set_empty();
            if let Some(&src) = args.first() {
                ops::py_set_update(set, src);
            }
            set
        }
        BuiltinId::Bytes => {
            if args.is_empty() {
                return crate::heap::alloc(PyObject::Bytes(Vec::new()));
            }
            if let Some(ps) = args[0].as_obj().and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(s) => Some(s.clone()),
                    _ => None,
                }))
                .flatten()
            }) {
                let enc_arg = args
                    .get(1)
                    .copied()
                    .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v));
                let Some(ev) = enc_arg else {
                    return crate::heap::raise_msg(
                        "TypeError",
                        "string argument without an encoding",
                    );
                };
                let enc = fmt::py_str(ev);
                let err = args
                    .get(2)
                    .copied()
                    .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
                    .map_or_else(|| "strict".to_owned(), fmt::py_str);
                return match crate::codecs::encode_pystr(&ps, &enc, &err) {
                    Some(bs) => crate::heap::alloc(PyObject::Bytes(bs)),
                    None => PyVal::NONE,
                };
            }
            if let Some(bs) = args[0].as_obj().and_then(|id| {
                (crate::arena::with_obj(id, |__o| match __o {
                    PyObject::Bytes(b) => Some(b.clone()),
                    _ => None,
                }))
                .flatten()
            }) {
                return crate::heap::alloc(PyObject::Bytes(bs));
            }
            if let Some(n) = crate::heap::as_i64(args[0]) {
                if n < 0 {
                    return crate::heap::raise_msg("ValueError", "negative count");
                }
                return crate::heap::alloc(PyObject::Bytes(vec![0u8; n as usize]));
            }
            let items = ops::collect_iterable(args[0]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let mut bs = Vec::with_capacity(items.len());
            for v in items {
                let Some(n) = crate::heap::as_i64(v) else {
                    return crate::heap::raise_msg(
                        "TypeError",
                        "bytes iterable elements must be integers",
                    );
                };
                if !(0..=255).contains(&n) {
                    return crate::heap::raise_msg("ValueError", "bytes must be in range(0, 256)");
                }
                bs.push(n as u8);
            }
            crate::heap::alloc(PyObject::Bytes(bs))
        }
        BuiltinId::Complex => {
            let r = args
                .first()
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            let i = args
                .get(1)
                .and_then(|&v| crate::heap::as_f64(v))
                .unwrap_or(0.0);
            crate::heap::alloc(PyObject::Complex(r, i))
        }
        BuiltinId::Chr => {
            let Some(cp) = args.first().and_then(|&v| crate::heap::as_i64(v)) else {
                return crate::heap::raise_msg("TypeError", "chr() requires an integer");
            };
            if !(0..=0x10_FFFF).contains(&cp) {
                return crate::heap::raise_msg("ValueError", "chr() arg not in range(0x110000)");
            }
            let cp = cp as u32;
            if cp < 128 {
                crate::heap::ascii_char_val(cp as u8)
            } else {
                crate::heap::make_pystr(crate::str_storage::PyStr::from_codepoint(cp))
            }
        }
        BuiltinId::Ord => {
            let code = args.first().and_then(|&v| {
                v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) if s.char_len() == 1 => s.codepoint_at(0).map(i64::from),
                        PyObject::Bytes(b) if b.len() == 1 => Some(i64::from(b[0])),
                        _ => None,
                    }))
                    .flatten()
                })
            });
            match code {
                Some(cp) => crate::heap::make_int(cp),
                None => crate::heap::raise_msg("TypeError", "ord() expected a character"),
            }
        }
        BuiltinId::Repr => {
            let r = args.first().map_or_else(String::new, |&v| fmt::py_repr(v));
            crate::heap::make_str(r)
        }
        BuiltinId::Ascii => {
            let r = args.first().map_or_else(String::new, |&v| fmt::py_ascii(v));
            crate::heap::make_str(r)
        }
        BuiltinId::Type => match args.len() {
            1 => with_rt(|rt| rt.type_of(args[0])),
            3 => {
                let name = fmt::py_str(args[0]);
                let bases = ops::collect_iterable(args[1]);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                let type_cls = with_rt(|rt| {
                    rt.type_classes
                        .get(&BuiltinType::Type)
                        .copied()
                        .unwrap_or(PyVal::NONE)
                });
                object_model::create_class_from_type(type_cls, &name, &bases, args[2], kw)
            }
            _ => crate::heap::raise_msg("TypeError", "type() takes 1 or 3 arguments"),
        },
        BuiltinId::IsInstance => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "isinstance expected 2 args");
            }
            let inst = args[0];
            let target = args[1];
            fn check_inst(inst: PyVal, target: PyVal, depth: u8) -> Result<bool, ()> {
                if depth > 16 {
                    return Ok(false);
                }
                if let Some(tid) = target.as_obj() {
                    enum TargetKind {
                        Tuple(Vec<PyVal>),
                        NativeCheck(PyVal),
                        MetaCheck(PyVal),
                        MemoryView,
                        Normal,
                    }
                    let kind = crate::arena::with_obj(tid, |o| match o {
                        PyObject::Tuple(elts) => TargetKind::Tuple(elts.clone()),
                        PyObject::NativeObj { attrs, .. } => attrs
                            .iter()
                            .find(|(k, _)| k == "__instancecheck__")
                            .map_or(TargetKind::Normal, |(_, m)| TargetKind::NativeCheck(*m)),
                        PyObject::Class(c) => TargetKind::MetaCheck(c.metaclass),
                        PyObject::BuiltinFn(BuiltinId::MemoryView) => TargetKind::MemoryView,
                        _ => TargetKind::Normal,
                    })
                    .unwrap_or(TargetKind::Normal);
                    match kind {
                        TargetKind::Tuple(elts) => {
                            for t in elts {
                                if check_inst(inst, t, depth + 1)? {
                                    return Ok(true);
                                }
                            }
                            return Ok(false);
                        }
                        TargetKind::NativeCheck(m) => {
                            let r = ops::call_value(m, &[inst], &[]);
                            if ops::has_exc() {
                                return Err(());
                            }
                            return Ok(ops::py_truthy(r));
                        }
                        TargetKind::MetaCheck(meta) => {
                            if let Some(m) =
                                crate::heap::class_lookup_arena(meta, "__instancecheck__")
                            {
                                let r = ops::call_value(m, &[target, inst], &[]);
                                if ops::has_exc() {
                                    return Err(());
                                }
                                return Ok(ops::py_truthy(r));
                            }
                        }
                        TargetKind::MemoryView => {
                            let is_mv = inst.as_obj().is_some_and(|oid| {
                                crate::arena::with_obj(oid, |o| {
                                    matches!(
                                        o,
                                        PyObject::NativeObj { type_name, .. }
                                            if type_name == "memoryview"
                                    )
                                })
                                .unwrap_or(false)
                            });
                            return Ok(is_mv);
                        }
                        TargetKind::Normal => {}
                    }
                }
                let obj_ty = with_rt(|rt| rt.type_of(inst));
                Ok(crate::heap::is_subclass_arena(obj_ty, target))
            }
            match check_inst(inst, target, 0) {
                Ok(b) => PyVal::from_bool(b),
                Err(()) => PyVal::NONE,
            }
        }
        BuiltinId::IsSubclass => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "issubclass expected 2 args");
            }
            let sub = args[0];
            let target = args[1];
            fn check_sub(sub: PyVal, target: PyVal, depth: u8) -> Result<bool, ()> {
                if depth > 16 {
                    return Ok(false);
                }
                if let Some(tid) = target.as_obj() {
                    enum TargetKind {
                        Tuple(Vec<PyVal>),
                        NativeCheck(PyVal),
                        MetaCheck(PyVal),
                        Normal,
                    }
                    let kind = crate::arena::with_obj(tid, |o| match o {
                        PyObject::Tuple(elts) => TargetKind::Tuple(elts.clone()),
                        PyObject::NativeObj { attrs, .. } => attrs
                            .iter()
                            .find(|(k, _)| k == "__subclasscheck__")
                            .map_or(TargetKind::Normal, |(_, m)| TargetKind::NativeCheck(*m)),
                        PyObject::Class(c) => TargetKind::MetaCheck(c.metaclass),
                        _ => TargetKind::Normal,
                    })
                    .unwrap_or(TargetKind::Normal);
                    match kind {
                        TargetKind::Tuple(elts) => {
                            for t in elts {
                                if check_sub(sub, t, depth + 1)? {
                                    return Ok(true);
                                }
                            }
                            return Ok(false);
                        }
                        TargetKind::NativeCheck(m) => {
                            let r = ops::call_value(m, &[sub], &[]);
                            if ops::has_exc() {
                                return Err(());
                            }
                            return Ok(ops::py_truthy(r));
                        }
                        TargetKind::MetaCheck(meta) => {
                            if let Some(m) =
                                crate::heap::class_lookup_arena(meta, "__subclasscheck__")
                            {
                                let r = ops::call_value(m, &[target, sub], &[]);
                                if ops::has_exc() {
                                    return Err(());
                                }
                                return Ok(ops::py_truthy(r));
                            }
                        }
                        TargetKind::Normal => {}
                    }
                }
                Ok(crate::heap::is_subclass_arena(sub, target))
            }
            match check_sub(sub, target, 0) {
                Ok(b) => PyVal::from_bool(b),
                Err(()) => PyVal::NONE,
            }
        }
        _ => PyVal::NONE,
    }
}
