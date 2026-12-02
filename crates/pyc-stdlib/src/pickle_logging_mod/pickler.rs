//! Pickle protocol 0-5 serializer (`Pickler`).

#[allow(unused_imports)]
use super::*;

impl Pickler {
    pub(super) fn new(proto: i64, buffers_cb: Option<PyVal>) -> Self {
        Self {
            proto,
            out: Vec::with_capacity(256),
            memo: HashMap::new(),
            buffers_cb,
        }
    }

    pub(super) fn dump(&mut self, val: PyVal) -> Result<Vec<u8>, String> {
        if self.proto >= 2 {
            self.out.push(OP_PROTO);
            self.out.push(self.proto as u8);
        }
        let body_start = self.out.len();
        self.save(val)?;
        self.out.push(OP_STOP);

        if self.proto >= 4 {
            let body_len = (self.out.len() - body_start) as u64;
            let mut framed = Vec::with_capacity(self.out.len() + 9);
            framed.extend_from_slice(&self.out[..body_start]);
            framed.push(OP_FRAME);
            framed.extend_from_slice(&body_len.to_le_bytes());
            framed.extend_from_slice(&self.out[body_start..]);
            return Ok(framed);
        }
        Ok(std::mem::take(&mut self.out))
    }

    pub(super) fn write_memoize(&mut self, oid: u32) {
        let idx = self.memo.len();
        self.memo.insert(oid, idx);
        if self.proto >= 4 {
            self.out.push(OP_MEMOIZE);
        } else if self.proto >= 1 {
            if idx < 256 {
                self.out.push(OP_BINPUT);
                self.out.push(idx as u8);
            } else {
                self.out.push(OP_LONG_BINPUT);
                self.out.extend_from_slice(&(idx as u32).to_le_bytes());
            }
        } else {
            self.out.push(OP_PUT);
            self.out.extend_from_slice(format!("{idx}\n").as_bytes());
        }
    }

    pub(super) fn write_get(&mut self, idx: usize) {
        if self.proto >= 1 {
            if idx < 256 {
                self.out.push(OP_BINGET);
                self.out.push(idx as u8);
            } else {
                self.out.push(OP_LONG_BINGET);
                self.out.extend_from_slice(&(idx as u32).to_le_bytes());
            }
        } else {
            self.out.push(OP_GET);
            self.out.extend_from_slice(format!("{idx}\n").as_bytes());
        }
    }

    pub(super) fn write_str(&mut self, s: &str) {
        let b = s.as_bytes();
        if self.proto >= 4 && b.len() < 256 {
            self.out.push(OP_SHORT_BINUNICODE);
            self.out.push(b.len() as u8);
            self.out.extend_from_slice(b);
        } else if self.proto >= 1 && b.len() <= u32::MAX as usize {
            self.out.push(OP_BINUNICODE);
            self.out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            self.out.extend_from_slice(b);
        } else if self.proto >= 4 {
            self.out.push(OP_BINUNICODE8);
            self.out.extend_from_slice(&(b.len() as u64).to_le_bytes());
            self.out.extend_from_slice(b);
        } else {
            self.out.push(OP_UNICODE);
            for ch in s.chars() {
                match ch {
                    '\\' => self.out.extend_from_slice(b"\\u005c"),
                    '\0' => self.out.extend_from_slice(b"\\u0000"),
                    '\n' => self.out.extend_from_slice(b"\\u000a"),
                    '\r' => self.out.extend_from_slice(b"\\u000d"),
                    c if c.is_ascii() => self.out.push(c as u8),
                    c => {
                        let cp = c as u32;
                        if cp <= 0xffff {
                            self.out
                                .extend_from_slice(format!("\\u{cp:04x}").as_bytes());
                        } else {
                            self.out
                                .extend_from_slice(format!("\\U{cp:08x}").as_bytes());
                        }
                    }
                }
            }
            self.out.push(b'\n');
        }
    }

    pub(super) fn write_bytes(&mut self, b: &[u8]) {
        if self.proto >= 3 {
            if b.len() < 256 {
                self.out.push(OP_SHORT_BINBYTES);
                self.out.push(b.len() as u8);
            } else if b.len() <= u32::MAX as usize {
                self.out.push(OP_BINBYTES);
                self.out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            } else {
                self.out.push(OP_BINBYTES8);
                self.out.extend_from_slice(&(b.len() as u64).to_le_bytes());
            }
            self.out.extend_from_slice(b);
        } else {
            // Protocols 0-2 encode bytes via `_codecs.encode(latin1_str, 'latin1')`.
            self.write_global("_codecs", "encode");
            let latin: String = b.iter().map(|&x| char::from(x)).collect();
            if self.proto >= 2 {
                self.write_str(&latin);
                self.write_str("latin1");
                self.out.push(OP_TUPLE2);
            } else {
                self.out.push(OP_MARK);
                self.write_str(&latin);
                self.write_str("latin1");
                self.out.push(OP_TUPLE);
            }
            self.out.push(OP_REDUCE);
        }
    }

    pub(super) fn write_global(&mut self, module: &str, name: &str) {
        if self.proto >= 4 {
            self.write_str(module);
            self.write_str(name);
            self.out.push(OP_STACK_GLOBAL);
        } else {
            self.out.push(OP_GLOBAL);
            self.out.extend_from_slice(module.as_bytes());
            self.out.push(b'\n');
            self.out.extend_from_slice(name.as_bytes());
            self.out.push(b'\n');
        }
    }

    pub(super) fn write_int(&mut self, n: i64) {
        if self.proto >= 1 {
            if (0..=255).contains(&n) {
                self.out.push(OP_BININT1);
                self.out.push(n as u8);
            } else if (0..=65_535).contains(&n) {
                self.out.push(OP_BININT2);
                self.out.extend_from_slice(&(n as u16).to_le_bytes());
            } else if i32::try_from(n).is_ok() {
                self.out.push(OP_BININT);
                self.out.extend_from_slice(&(n as i32).to_le_bytes());
            } else {
                self.write_bigint(&BigInt::from(n));
            }
        } else {
            self.out.push(OP_INT);
            self.out.extend_from_slice(format!("{n}\n").as_bytes());
        }
    }

    pub(super) fn write_bigint(&mut self, n: &BigInt) {
        if self.proto >= 2 {
            let bytes = encode_bigint_twos_complement(n);
            if bytes.len() < 256 {
                self.out.push(OP_LONG1);
                self.out.push(bytes.len() as u8);
            } else {
                self.out.push(OP_LONG4);
                self.out
                    .extend_from_slice(&(bytes.len() as i32).to_le_bytes());
            }
            self.out.extend_from_slice(&bytes);
        } else {
            self.out.push(OP_LONG);
            self.out.extend_from_slice(format!("{n}L\n").as_bytes());
        }
    }

    pub(super) fn save(&mut self, val: PyVal) -> Result<(), String> {
        if val.is_none() {
            self.out.push(OP_NONE);
            return Ok(());
        }
        if let Some(b) = val.as_bool() {
            if self.proto >= 2 {
                self.out.push(if b { OP_NEWTRUE } else { OP_NEWFALSE });
            } else {
                self.out
                    .extend_from_slice(if b { b"I01\n" } else { b"I00\n" });
            }
            return Ok(());
        }
        if let Some(n) = val.as_inline_int() {
            self.write_int(n);
            return Ok(());
        }
        if let Some(f) = val.as_float() {
            if self.proto >= 1 {
                self.out.push(OP_BINFLOAT);
                self.out.extend_from_slice(&f.to_bits().to_be_bytes());
            } else {
                self.out.push(OP_FLOAT);
                self.out.extend_from_slice(format!("{f:?}\n").as_bytes());
            }
            return Ok(());
        }

        let Some(oid) = val.as_obj() else {
            return Err("cannot pickle non-object sentinel".to_owned());
        };
        if let Some(&idx) = self.memo.get(&oid.0) {
            self.write_get(idx);
            return Ok(());
        }

        // Check `PickleBuffer` first for protocol 5 out-of-band buffers!
        if let Some(pb) = extract_payload::<PickleBufferPayload>(val) {
            let raw = pb.0.lock().ok().map(|g| g.clone()).unwrap_or_default();
            if self.proto >= 5
                && let Some(cb) = self.buffers_cb
            {
                let _ = ops::call_value(cb, &[val], &[]);
                if ops::has_exc() {
                    ops::clear_exc();
                    return Err("buffer_callback raised an exception".to_owned());
                }
                self.out.push(OP_NEXT_BUFFER);
                return Ok(());
            }
            self.write_bytes(&raw);
            self.write_memoize(oid.0);
            return Ok(());
        }

        enum Snap {
            BigInt(BigInt),
            Str(String),
            Bytes(Vec<u8>),
            ListRef,
            Tuple(Vec<PyVal>),
            Dict(Vec<(PyVal, PyVal)>),
            Set(Vec<PyVal>),
            Class(String),
            Func(String),
            InstanceRaw {
                cls: PyVal,
                shape_id: u32,
                slots: Vec<PyVal>,
            },
            Unsupported(String),
        }

        let snap = pyc_rt::arena::with_obj(oid, |o| match o {
            PyObject::BigInt(bi) => Snap::BigInt(bi.clone()),
            PyObject::Str(s) => Snap::Str(s.to_owned_string()),
            PyObject::Bytes(b) => Snap::Bytes(b.clone()),
            PyObject::List(_) => Snap::ListRef,
            PyObject::Tuple(t) => Snap::Tuple(t.clone()),
            PyObject::Dict(d) => Snap::Dict(d.iter_pairs().collect()),
            PyObject::Set(s) => Snap::Set(s.iter_items().collect()),
            PyObject::Class(c) => Snap::Class(c.name.clone()),
            PyObject::Func(f) => Snap::Func(f.name.clone()),
            PyObject::Instance(inst) => Snap::InstanceRaw {
                cls: inst.class,
                shape_id: inst.shape_id,
                slots: inst.slots.clone(),
            },
            _ => Snap::Unsupported("object".to_owned()),
        })
        .unwrap_or_else(|| Snap::Unsupported("object".to_owned()));

        match snap {
            Snap::BigInt(bi) => {
                self.write_bigint(&bi);
            }
            Snap::Str(s) => {
                self.write_str(&s);
                self.write_memoize(oid.0);
            }
            Snap::Bytes(b) => {
                if self.proto < 3 {
                    self.write_global("_codecs", "encode");
                    self.out.push(OP_MARK);
                    let latin: String = b.iter().map(|&x| char::from(x)).collect();
                    self.write_str(&latin);
                    self.write_str("latin1");
                    self.out.push(OP_TUPLE);
                    self.out.push(OP_REDUCE);
                } else {
                    self.write_bytes(&b);
                }
                self.write_memoize(oid.0);
            }
            Snap::ListRef => {
                let items = pyc_rt::list_storage::list_to_vals_in_rt(oid).unwrap_or_default();
                if self.proto >= 1 {
                    self.out.push(OP_EMPTY_LIST);
                } else {
                    self.out.push(OP_MARK);
                    self.out.push(OP_LIST);
                }
                self.write_memoize(oid.0);
                if !items.is_empty() {
                    if self.proto >= 1 {
                        self.out.push(OP_MARK);
                        for it in items {
                            self.save(it)?;
                        }
                        self.out.push(OP_APPENDS);
                    } else {
                        for it in items {
                            self.save(it)?;
                            self.out.push(OP_APPEND);
                        }
                    }
                }
            }
            Snap::Tuple(items) => {
                if items.is_empty() {
                    if self.proto >= 1 {
                        self.out.push(OP_EMPTY_TUPLE);
                    } else {
                        self.out.push(OP_MARK);
                        self.out.push(OP_TUPLE);
                    }
                } else if self.proto >= 2 && items.len() <= 3 {
                    for it in &items {
                        self.save(*it)?;
                    }
                    self.out.push(match items.len() {
                        1 => OP_TUPLE1,
                        2 => OP_TUPLE2,
                        _ => OP_TUPLE3,
                    });
                    self.write_memoize(oid.0);
                } else {
                    self.out.push(OP_MARK);
                    for it in items {
                        self.save(it)?;
                    }
                    self.out.push(OP_TUPLE);
                    self.write_memoize(oid.0);
                }
            }
            Snap::Dict(pairs) => {
                if self.proto >= 1 {
                    self.out.push(OP_EMPTY_DICT);
                } else {
                    self.out.push(OP_MARK);
                    self.out.push(OP_DICT);
                }
                self.write_memoize(oid.0);
                if !pairs.is_empty() {
                    if self.proto >= 1 {
                        self.out.push(OP_MARK);
                        for (k, v) in pairs {
                            self.save(k)?;
                            self.save(v)?;
                        }
                        self.out.push(OP_SETITEMS);
                    } else {
                        for (k, v) in pairs {
                            self.save(k)?;
                            self.save(v)?;
                            self.out.push(OP_SETITEM);
                        }
                    }
                }
            }
            Snap::Set(items) => {
                if self.proto >= 4 {
                    self.out.push(OP_EMPTY_SET);
                    self.write_memoize(oid.0);
                    if !items.is_empty() {
                        self.out.push(OP_MARK);
                        for it in items {
                            self.save(it)?;
                        }
                        self.out.push(OP_ADDITEMS);
                    }
                } else {
                    self.write_global("builtins", "set");
                    self.out.push(OP_MARK);
                    let lst = py_list_val(items);
                    self.save(lst)?;
                    self.out.push(OP_TUPLE);
                    self.out.push(OP_REDUCE);
                    self.write_memoize(oid.0);
                }
            }
            Snap::Class(name) | Snap::Func(name) => {
                self.write_global("__main__", &name);
                self.write_memoize(oid.0);
            }
            Snap::InstanceRaw {
                cls,
                shape_id,
                slots,
            } => {
                let cls_name = cls
                    .as_obj()
                    .and_then(|cid| {
                        pyc_rt::arena::with_obj(cid, |co| match co {
                            PyObject::Class(c) => Some(c.name.clone()),
                            _ => None,
                        })
                        .flatten()
                    })
                    .unwrap_or_else(|| "object".to_owned());
                let names = pyc_rt::heap::with_shapes(|s| s.names(shape_id).to_vec());
                let attrs: Vec<(String, PyVal)> = names.into_iter().zip(slots).collect();
                // 1. Honor custom `__reduce_ex__` / `__reduce__` if defined on the user class!
                let custom_reduce = cls.as_obj().and_then(|cid| {
                    pyc_rt::heap::class_lookup_arena(cls, "__reduce_ex__")
                        .map(|m| (m, true))
                        .or_else(|| {
                            let _ = cid;
                            pyc_rt::heap::class_lookup_arena(cls, "__reduce__").map(|m| (m, false))
                        })
                });
                if let Some((rm, is_ex)) = custom_reduce {
                    let red = if is_ex {
                        ops::call_value(rm, &[val, py_int_val(self.proto)], &[])
                    } else {
                        ops::call_value(rm, &[val], &[])
                    };
                    if ops::has_exc() {
                        ops::clear_exc();
                        return Err("__reduce__ raised an exception".to_owned());
                    }
                    let elems = collect_seq(red);
                    if elems.len() >= 2 {
                        self.save(elems[0])?;
                        self.save(elems[1])?;
                        self.out.push(OP_REDUCE);
                        self.write_memoize(oid.0);
                        if let Some(&state_v) = elems.get(2)
                            && !state_v.is_none()
                        {
                            self.save(state_v)?;
                            self.out.push(OP_BUILD);
                        }
                        return Ok(());
                    }
                }
                // 2. Standard class instance pickling (`NEWOBJ` + optional `__getstate__`/dict `BUILD`).
                let state_val =
                    if let Some(gs) = pyc_rt::heap::class_lookup_arena(cls, "__getstate__") {
                        let sv = ops::call_value(gs, &[val], &[]);
                        if ops::has_exc() {
                            ops::clear_exc();
                            return Err("__getstate__ raised an exception".to_owned());
                        }
                        sv
                    } else {
                        let pairs: Vec<(PyVal, PyVal)> =
                            attrs.into_iter().map(|(k, v)| (py_str_val(k), v)).collect();
                        py_dict_val(pairs)
                    };
                if self.proto >= 2 {
                    self.write_global("__main__", &cls_name);
                    self.out.push(OP_EMPTY_TUPLE);
                    self.out.push(OP_NEWOBJ);
                } else {
                    self.write_global("copyreg", "_reconstructor");
                    self.out.push(OP_MARK);
                    self.write_global("__main__", &cls_name);
                    self.write_global("builtins", "object");
                    self.out.push(OP_NONE);
                    self.out.push(OP_TUPLE);
                    self.out.push(OP_REDUCE);
                }
                self.write_memoize(oid.0);
                if !state_val.is_none() {
                    self.save(state_val)?;
                    self.out.push(OP_BUILD);
                }
            }
            Snap::Unsupported(t) => {
                return Err(format!("can't pickle {t} objects"));
            }
        }
        Ok(())
    }
}
