//! Pickle protocol 0-5 deserializer (`Unpickler`) and escape decoders.

#[allow(unused_imports)]
use super::*;

pub(super) struct Unpickler<'a> {
    pub(super) data: &'a [u8],
    pub(super) pos: usize,
    pub(super) stack: Vec<PyVal>,
    pub(super) marks: Vec<usize>,
    pub(super) memo: HashMap<usize, PyVal>,
    pub(super) buffers: Vec<PyVal>,
    pub(super) buf_idx: usize,
}

impl<'a> Unpickler<'a> {
    pub(super) fn new(data: &'a [u8], buffers: Vec<PyVal>) -> Self {
        Self {
            data,
            pos: 0,
            stack: Vec::with_capacity(32),
            marks: Vec::new(),
            memo: HashMap::new(),
            buffers,
            buf_idx: 0,
        }
    }

    pub(super) fn read_byte(&mut self) -> Result<u8, String> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| "Ran out of input".to_owned())?;
        self.pos += 1;
        Ok(b)
    }

    pub(super) fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "pickle length overflow".to_owned())?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| "Ran out of input".to_owned())?;
        self.pos = end;
        Ok(slice)
    }

    pub(super) fn read_line_bytes(&mut self) -> Result<&'a [u8], String> {
        let start = self.pos;
        while self.pos < self.data.len() {
            if self.data[self.pos] == b'\n' {
                let mut end = self.pos;
                self.pos += 1;
                if end > start && self.data[end - 1] == b'\r' {
                    end -= 1;
                }
                return Ok(&self.data[start..end]);
            }
            self.pos += 1;
        }
        Err("Ran out of input reading pickle line".to_owned())
    }

    pub(super) fn read_line(&mut self) -> Result<String, String> {
        let raw = self.read_line_bytes()?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }

    pub(super) fn pop(&mut self) -> Result<PyVal, String> {
        self.stack
            .pop()
            .ok_or_else(|| "pickle stack underflow".to_owned())
    }

    pub(super) fn pop_mark(&mut self) -> Result<Vec<PyVal>, String> {
        let mark = self
            .marks
            .pop()
            .ok_or_else(|| "pickle mark stack underflow".to_owned())?;
        Ok(self.stack.split_off(mark))
    }

    pub(super) fn resolve_global(module: &str, name: &str) -> Result<PyVal, String> {
        // Handle `copyreg._reconstructor` built-in helper for protocol 0/1 class instances!
        if (module == "copyreg" || module == "copy_reg") && name == "_reconstructor" {
            return Ok(make_fn("_reconstructor", |args, _| {
                if args.is_empty() {
                    return PyVal::NONE;
                }
                let cls = args[0];
                allocate_blank_instance(cls)
            }));
        }
        if module == "__builtin__" || module == "builtins" {
            if let Some(v) = with_rt(|rt| rt.builtins.get(name).copied()) {
                return Ok(v);
            }
            return Err(format!("Can't get attribute '{name}' on builtins"));
        }
        if module == "__main__" {
            if let Some(v) = with_rt(|rt| rt.globals.get(name).copied()) {
                return Ok(v);
            }
            if let Some(g) = pyc_rt::hooks::current_globals_frame() {
                let key = py_str_val(name);
                let val = ops::py_getitem(g, key);
                if !ops::has_exc() {
                    return Ok(val);
                }
                ops::clear_exc();
            }
            return Err(format!("Can't get attribute '{name}' on __main__"));
        }
        let mod_name = if module == "_codecs" {
            "codecs"
        } else {
            module
        };
        let mod_val = pyc_rt::hooks::import_module_full(mod_name);
        if ops::has_exc() {
            ops::clear_exc();
            return Err(format!("No module named '{module}'"));
        }
        let mut cur = mod_val;
        for part in name.split('.') {
            cur = ops::py_getattr(cur, part);
            if ops::has_exc() {
                ops::clear_exc();
                return Err(format!("Can't get attribute '{name}' on module '{module}'"));
            }
        }
        Ok(cur)
    }

    pub(super) fn load(&mut self) -> Result<PyVal, String> {
        loop {
            let op = self.read_byte()?;
            match op {
                OP_PROTO => {
                    let p = self.read_byte()?;
                    if i64::from(p) > HIGHEST_PROTOCOL {
                        return Err(format!("unsupported pickle protocol: {p}"));
                    }
                }
                OP_FRAME => {
                    let _ = self.read_exact(8)?;
                }
                OP_STOP => {
                    return self.pop();
                }
                OP_NONE => self.stack.push(PyVal::NONE),
                OP_NEWTRUE => self.stack.push(PyVal::TRUE),
                OP_NEWFALSE => self.stack.push(PyVal::FALSE),
                OP_INT => {
                    let line = self.read_line()?;
                    if line == "01" {
                        self.stack.push(PyVal::TRUE);
                    } else if line == "00" {
                        self.stack.push(PyVal::FALSE);
                    } else {
                        let n = line
                            .parse::<BigInt>()
                            .map_err(|_| format!("invalid pickle INT '{line}'"))?;
                        self.stack.push(make_int_from_bigint(n));
                    }
                }
                OP_BININT => {
                    let b: [u8; 4] = self.read_exact(4)?.try_into().map_err(|_| "bad BININT")?;
                    self.stack
                        .push(py_int_val(i64::from(i32::from_le_bytes(b))));
                }
                OP_BININT1 => {
                    let b = self.read_byte()?;
                    self.stack.push(py_int_val(i64::from(b)));
                }
                OP_BININT2 => {
                    let b: [u8; 2] = self.read_exact(2)?.try_into().map_err(|_| "bad BININT2")?;
                    self.stack
                        .push(py_int_val(i64::from(u16::from_le_bytes(b))));
                }
                OP_LONG => {
                    let line = self.read_line()?;
                    let trimmed = line.strip_suffix('L').unwrap_or(&line);
                    let n = trimmed
                        .parse::<BigInt>()
                        .map_err(|_| format!("invalid pickle LONG '{line}'"))?;
                    self.stack.push(make_int_from_bigint(n));
                }
                OP_LONG1 => {
                    let n = self.read_byte()? as usize;
                    let raw = self.read_exact(n)?;
                    self.stack
                        .push(make_int_from_bigint(decode_bigint_twos_complement(raw)));
                }
                OP_LONG4 => {
                    let b: [u8; 4] = self.read_exact(4)?.try_into().map_err(|_| "bad LONG4")?;
                    let n = i32::from_le_bytes(b);
                    if n < 0 {
                        return Err("negative LONG4 length".to_owned());
                    }
                    let raw = self.read_exact(n as usize)?;
                    self.stack
                        .push(make_int_from_bigint(decode_bigint_twos_complement(raw)));
                }
                OP_FLOAT => {
                    let line = self.read_line()?;
                    let f = line
                        .parse::<f64>()
                        .map_err(|_| format!("invalid pickle FLOAT '{line}'"))?;
                    self.stack.push(PyVal::from_float(f));
                }
                OP_BINFLOAT => {
                    let b: [u8; 8] = self.read_exact(8)?.try_into().map_err(|_| "bad BINFLOAT")?;
                    self.stack.push(PyVal::from_float(f64::from_be_bytes(b)));
                }
                OP_STRING => {
                    let line = self.read_line()?;
                    let s = unquote_pickle_string(&line);
                    self.stack.push(py_str_val(s));
                }
                OP_BINSTRING => {
                    let b: [u8; 4] = self
                        .read_exact(4)?
                        .try_into()
                        .map_err(|_| "bad BINSTRING")?;
                    let n = i32::from_le_bytes(b).max(0) as usize;
                    let raw = self.read_exact(n)?;
                    self.stack
                        .push(py_str_val(String::from_utf8_lossy(raw).into_owned()));
                }
                OP_SHORT_BINSTRING => {
                    let n = self.read_byte()? as usize;
                    let raw = self.read_exact(n)?;
                    self.stack
                        .push(py_str_val(String::from_utf8_lossy(raw).into_owned()));
                }
                OP_UNICODE => {
                    let raw = self.read_line_bytes()?;
                    let latin1: String = raw.iter().map(|&b| char::from(b)).collect();
                    self.stack
                        .push(py_str_val(decode_raw_unicode_escape(&latin1)));
                }
                OP_BINUNICODE => {
                    let b: [u8; 4] = self
                        .read_exact(4)?
                        .try_into()
                        .map_err(|_| "bad BINUNICODE")?;
                    let n = u32::from_le_bytes(b) as usize;
                    let raw = self.read_exact(n)?;
                    let s = String::from_utf8(raw.to_vec())
                        .map_err(|e| format!("invalid UTF-8 in pickle: {e}"))?;
                    self.stack.push(py_str_val(s));
                }
                OP_SHORT_BINUNICODE => {
                    let n = self.read_byte()? as usize;
                    let raw = self.read_exact(n)?;
                    let s = String::from_utf8(raw.to_vec())
                        .map_err(|e| format!("invalid UTF-8 in pickle: {e}"))?;
                    self.stack.push(py_str_val(s));
                }
                OP_BINUNICODE8 => {
                    let b: [u8; 8] = self
                        .read_exact(8)?
                        .try_into()
                        .map_err(|_| "bad BINUNICODE8")?;
                    let n = u64::from_le_bytes(b) as usize;
                    let raw = self.read_exact(n)?;
                    let s = String::from_utf8(raw.to_vec())
                        .map_err(|e| format!("invalid UTF-8 in pickle: {e}"))?;
                    self.stack.push(py_str_val(s));
                }
                OP_BINBYTES => {
                    let b: [u8; 4] = self.read_exact(4)?.try_into().map_err(|_| "bad BINBYTES")?;
                    let n = u32::from_le_bytes(b) as usize;
                    let raw = self.read_exact(n)?;
                    self.stack.push(py_bytes_val(raw.to_vec()));
                }
                OP_SHORT_BINBYTES => {
                    let n = self.read_byte()? as usize;
                    let raw = self.read_exact(n)?;
                    self.stack.push(py_bytes_val(raw.to_vec()));
                }
                OP_BINBYTES8 => {
                    let b: [u8; 8] = self
                        .read_exact(8)?
                        .try_into()
                        .map_err(|_| "bad BINBYTES8")?;
                    let n = u64::from_le_bytes(b) as usize;
                    let raw = self.read_exact(n)?;
                    self.stack.push(py_bytes_val(raw.to_vec()));
                }
                OP_BYTEARRAY8 => {
                    let b: [u8; 8] = self
                        .read_exact(8)?
                        .try_into()
                        .map_err(|_| "bad BYTEARRAY8")?;
                    let n = u64::from_le_bytes(b) as usize;
                    let raw = self.read_exact(n)?;
                    self.stack.push(py_bytes_val(raw.to_vec()));
                }
                OP_MARK => self.marks.push(self.stack.len()),
                OP_POP => {
                    let _ = self.pop()?;
                }
                OP_POP_MARK => {
                    let _ = self.pop_mark()?;
                }
                OP_DUP => {
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on DUP".to_owned())?;
                    self.stack.push(top);
                }
                OP_EMPTY_LIST => self.stack.push(py_list_val(Vec::new())),
                OP_LIST => {
                    let items = self.pop_mark()?;
                    self.stack.push(py_list_val(items));
                }
                OP_APPEND => {
                    let item = self.pop()?;
                    let list = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on APPEND".to_owned())?;
                    let app = ops::py_getattr(list, "append");
                    if !ops::has_exc() {
                        let _ = ops::call_value(app, &[item], &[]);
                    }
                    if ops::has_exc() {
                        ops::clear_exc();
                    }
                }
                OP_APPENDS => {
                    let items = self.pop_mark()?;
                    let list = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on APPENDS".to_owned())?;
                    let app = ops::py_getattr(list, "append");
                    if !ops::has_exc() {
                        for it in items {
                            let _ = ops::call_value(app, &[it], &[]);
                            if ops::has_exc() {
                                ops::clear_exc();
                                break;
                            }
                        }
                    } else {
                        ops::clear_exc();
                    }
                }
                OP_EMPTY_TUPLE => self.stack.push(py_tuple_val(Vec::new())),
                OP_TUPLE => {
                    let items = self.pop_mark()?;
                    self.stack.push(py_tuple_val(items));
                }
                OP_TUPLE1 => {
                    let a = self.pop()?;
                    self.stack.push(py_tuple_val(vec![a]));
                }
                OP_TUPLE2 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(py_tuple_val(vec![a, b]));
                }
                OP_TUPLE3 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(py_tuple_val(vec![a, b, c]));
                }
                OP_EMPTY_DICT => self.stack.push(py_dict_val(Vec::new())),
                OP_DICT => {
                    let items = self.pop_mark()?;
                    let mut pairs = Vec::with_capacity(items.len() / 2);
                    for &[k, v] in items.as_chunks::<2>().0 {
                        pairs.push((k, v));
                    }
                    self.stack.push(py_dict_val(pairs));
                }
                OP_SETITEM => {
                    let val = self.pop()?;
                    let key = self.pop()?;
                    let dict = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on SETITEM".to_owned())?;
                    ops::py_setitem(dict, key, val);
                }
                OP_SETITEMS => {
                    let items = self.pop_mark()?;
                    let dict = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on SETITEMS".to_owned())?;
                    for &[k, v] in items.as_chunks::<2>().0 {
                        ops::py_setitem(dict, k, v);
                    }
                }
                OP_EMPTY_SET => {
                    self.stack
                        .push(pyc_rt::dict_storage::alloc_set_from_items(Vec::new()));
                }
                OP_ADDITEMS => {
                    let items = self.pop_mark()?;
                    let set_v = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on ADDITEMS".to_owned())?;
                    if let Some(sid) = set_v.as_obj() {
                        for it in items {
                            let _ = pyc_rt::dict_storage::set_add(sid, it);
                        }
                    }
                }
                OP_FROZENSET => {
                    let items = self.pop_mark()?;
                    self.stack
                        .push(pyc_rt::dict_storage::alloc_set_from_items(items));
                }
                OP_PUT => {
                    let idx = self
                        .read_line()?
                        .parse::<usize>()
                        .map_err(|_| "bad PUT index")?;
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on PUT".to_owned())?;
                    pin(top);
                    self.memo.insert(idx, top);
                }
                OP_BINPUT => {
                    let idx = self.read_byte()? as usize;
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on BINPUT".to_owned())?;
                    pin(top);
                    self.memo.insert(idx, top);
                }
                OP_LONG_BINPUT => {
                    let b: [u8; 4] = self
                        .read_exact(4)?
                        .try_into()
                        .map_err(|_| "bad LONG_BINPUT")?;
                    let idx = u32::from_le_bytes(b) as usize;
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on LONG_BINPUT".to_owned())?;
                    pin(top);
                    self.memo.insert(idx, top);
                }
                OP_MEMOIZE => {
                    let idx = self.memo.len();
                    let top = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on MEMOIZE".to_owned())?;
                    pin(top);
                    self.memo.insert(idx, top);
                }
                OP_GET => {
                    let idx = self
                        .read_line()?
                        .parse::<usize>()
                        .map_err(|_| "bad GET index")?;
                    let v = *self
                        .memo
                        .get(&idx)
                        .ok_or_else(|| format!("memo key {idx} not found"))?;
                    self.stack.push(v);
                }
                OP_BINGET => {
                    let idx = self.read_byte()? as usize;
                    let v = *self
                        .memo
                        .get(&idx)
                        .ok_or_else(|| format!("memo key {idx} not found"))?;
                    self.stack.push(v);
                }
                OP_LONG_BINGET => {
                    let b: [u8; 4] = self
                        .read_exact(4)?
                        .try_into()
                        .map_err(|_| "bad LONG_BINGET")?;
                    let idx = u32::from_le_bytes(b) as usize;
                    let v = *self
                        .memo
                        .get(&idx)
                        .ok_or_else(|| format!("memo key {idx} not found"))?;
                    self.stack.push(v);
                }
                OP_GLOBAL => {
                    let module = self.read_line()?;
                    let name = self.read_line()?;
                    let obj = Self::resolve_global(&module, &name)?;
                    self.stack.push(obj);
                }
                OP_STACK_GLOBAL => {
                    let name = fmt::py_str(self.pop()?);
                    let module = fmt::py_str(self.pop()?);
                    let obj = Self::resolve_global(&module, &name)?;
                    self.stack.push(obj);
                }
                OP_REDUCE => {
                    let args_v = self.pop()?;
                    let func = self.pop()?;
                    let args = collect_seq(args_v);
                    let res = ops::call_value(func, &args, &[]);
                    if ops::has_exc() {
                        let emsg = fmt::py_str(ops::get_exc());
                        ops::clear_exc();
                        return Err(format!("pickle REDUCE call failed: {emsg}"));
                    }
                    self.stack.push(res);
                }
                OP_NEWOBJ => {
                    let args_v = self.pop()?;
                    let cls = self.pop()?;
                    let args = collect_seq(args_v);
                    let obj = construct_newobj(cls, &args, &[])?;
                    self.stack.push(obj);
                }
                OP_NEWOBJ_EX => {
                    let kwargs_v = self.pop()?;
                    let args_v = self.pop()?;
                    let cls = self.pop()?;
                    let args = collect_seq(args_v);
                    let mut kw = Vec::new();
                    if let Some(did) = kwargs_v.as_obj() {
                        let pairs = pyc_rt::arena::with_obj(did, |o| match o {
                            PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                            _ => Vec::new(),
                        })
                        .unwrap_or_default();
                        for (k, v) in pairs {
                            kw.push((fmt::py_str(k), v));
                        }
                    }
                    let obj = construct_newobj(cls, &args, &kw)?;
                    self.stack.push(obj);
                }
                OP_INST => {
                    let module = self.read_line()?;
                    let name = self.read_line()?;
                    let args = self.pop_mark()?;
                    let cls = Self::resolve_global(&module, &name)?;
                    let inst = ops::call_value(cls, &args, &[]);
                    if ops::has_exc() {
                        ops::clear_exc();
                        return Err("pickle INST construction failed".to_owned());
                    }
                    self.stack.push(inst);
                }
                OP_OBJ => {
                    let mut items = self.pop_mark()?;
                    if items.is_empty() {
                        return Err("empty OBJ arguments".to_owned());
                    }
                    let cls = items.remove(0);
                    let inst = ops::call_value(cls, &items, &[]);
                    if ops::has_exc() {
                        ops::clear_exc();
                        return Err("pickle OBJ construction failed".to_owned());
                    }
                    self.stack.push(inst);
                }
                OP_BUILD => {
                    let state = self.pop()?;
                    let inst = *self
                        .stack
                        .last()
                        .ok_or_else(|| "pickle stack underflow on BUILD".to_owned())?;
                    apply_build_state(inst, state)?;
                }
                OP_NEXT_BUFFER => {
                    let buf = *self
                        .buffers
                        .get(self.buf_idx)
                        .ok_or_else(|| "not enough out-of-band buffers".to_owned())?;
                    self.buf_idx += 1;
                    self.stack.push(buf);
                }
                OP_READONLY_BUFFER => {
                    // Leave buffer on top of stack cleanly.
                }
                other => {
                    return Err(format!("unsupported pickle opcode 0x{other:02x}"));
                }
            }
        }
    }
}

pub(super) fn allocate_blank_instance(cls: PyVal) -> PyVal {
    pyc_rt::object_model::object_new(cls)
}

pub(super) fn construct_newobj(
    cls: PyVal,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> Result<PyVal, String> {
    if let Some(new_m) = pyc_rt::heap::class_lookup_arena(cls, "__new__") {
        let mut call_args = Vec::with_capacity(args.len() + 1);
        call_args.push(cls);
        call_args.extend_from_slice(args);
        let obj = ops::call_value(new_m, &call_args, kw);
        if !ops::has_exc() {
            return Ok(obj);
        }
        ops::clear_exc();
    }
    Ok(allocate_blank_instance(cls))
}

pub(super) fn apply_build_state(inst: PyVal, state: PyVal) -> Result<(), String> {
    if let Some(iid) = inst.as_obj() {
        let cls_opt = pyc_rt::arena::with_obj(iid, |o| match o {
            PyObject::Instance(i) => Some(i.class),
            _ => None,
        })
        .flatten();
        if let Some(cls) = cls_opt
            && let Some(setstate_m) = pyc_rt::heap::class_lookup_arena(cls, "__setstate__")
        {
            let _ = ops::call_value(setstate_m, &[inst, state], &[]);
            if ops::has_exc() {
                ops::clear_exc();
                return Err("__setstate__ failed".to_owned());
            }
            return Ok(());
        }
    }
    // Check `(dict_state, slot_state)` 2-tuple or plain dict state.
    let (dict_part, slot_part) = if let Some(sid) = state.as_obj() {
        pyc_rt::arena::with_obj(sid, |o| match o {
            PyObject::Tuple(t) if t.len() == 2 => (t[0], t[1]),
            _ => (state, PyVal::NONE),
        })
        .unwrap_or((state, PyVal::NONE))
    } else {
        (state, PyVal::NONE)
    };

    for part in [dict_part, slot_part] {
        if let Some(did) = part.as_obj() {
            let pairs = pyc_rt::arena::with_obj(did, |o| match o {
                PyObject::Dict(d) => d.iter_pairs().collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .unwrap_or_default();
            for (k, v) in pairs {
                let kname = fmt::py_str(k);
                ops::py_setattr(inst, &kname, v);
                if ops::has_exc() {
                    ops::clear_exc();
                }
            }
        }
    }
    Ok(())
}

pub(super) fn unquote_pickle_string(s: &str) -> String {
    let trimmed =
        if (s.starts_with('\'') && s.ends_with('\'')) || (s.starts_with('"') && s.ends_with('"')) {
            &s[1..s.len() - 1]
        } else {
            s
        };
    decode_raw_unicode_escape(trimmed)
}

pub(super) fn decode_raw_unicode_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            match chars[i + 1] {
                'u' if i + 6 <= chars.len() => {
                    let hex: String = chars[i + 2..i + 6].iter().collect();
                    if let Ok(cp) = u32::from_str_radix(&hex, 16)
                        && let Some(c) = char::from_u32(cp)
                    {
                        out.push(c);
                        i += 6;
                        continue;
                    }
                }
                'U' if i + 10 <= chars.len() => {
                    let hex: String = chars[i + 2..i + 10].iter().collect();
                    if let Ok(cp) = u32::from_str_radix(&hex, 16)
                        && let Some(c) = char::from_u32(cp)
                    {
                        out.push(c);
                        i += 10;
                        continue;
                    }
                }
                'x' if i + 4 <= chars.len() => {
                    let hex: String = chars[i + 2..i + 4].iter().collect();
                    if let Ok(cp) = u32::from_str_radix(&hex, 16)
                        && let Some(c) = char::from_u32(cp)
                    {
                        out.push(c);
                        i += 4;
                        continue;
                    }
                }
                'n' => {
                    out.push('\n');
                    i += 2;
                    continue;
                }
                'r' => {
                    out.push('\r');
                    i += 2;
                    continue;
                }
                't' => {
                    out.push('\t');
                    i += 2;
                    continue;
                }
                '\\' => {
                    out.push('\\');
                    i += 2;
                    continue;
                }
                '\'' => {
                    out.push('\'');
                    i += 2;
                    continue;
                }
                '"' => {
                    out.push('"');
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}
