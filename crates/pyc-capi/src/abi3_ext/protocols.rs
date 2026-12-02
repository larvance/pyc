//! `PyIter_*`, `PySequence_*`, `PyMapping_*`, `PyNumber_*`, string/bytes/bytearray/memoryview, and `PyStructSequence_*`.

#[allow(unused_imports)]
use super::*;

// =========================================================================
// `PyIter_*`, `PySequence_*`, `PyMapping_*`, `PyNumber_*`
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyObject_GetIter(o: *mut PycPyObject) -> *mut PycPyObject {
    let it = ops::py_get_iter(unsafe { ptr_to_pyval_borrowed(o) });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(it)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyIter_Next(it: *mut PycPyObject) -> *mut PycPyObject {
    let item = ops::py_iter_next(unsafe { ptr_to_pyval_borrowed(it) });
    if item == PyVal::STOP_ITER {
        return std::ptr::null_mut();
    }
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    box_pyval(item)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Check(o: *mut PycPyObject) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    let is_seq = v.as_obj().is_some_and(|id| {
        pyc_rt::arena::with_obj(id, |obj| {
            matches!(
                obj,
                PycObj::List(_) | PycObj::Tuple(_) | PycObj::Str(_) | PycObj::Bytes(_)
            )
        })
        .unwrap_or(false)
    });
    c_int::from(is_seq)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Size(o: *mut PycPyObject) -> isize {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    ops::py_len(v).unwrap_or(-1) as isize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_GetItem(o: *mut PycPyObject, i: isize) -> *mut PycPyObject {
    let res = ops::py_getitem(
        unsafe { ptr_to_pyval_borrowed(o) },
        pyc_rt::heap::make_int(i as i64),
    );
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_List(o: *mut PycPyObject) -> *mut PycPyObject {
    let items = ops::collect_iterable(unsafe { ptr_to_pyval_borrowed(o) });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(pyc_rt::heap::make_list(items))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Tuple(o: *mut PycPyObject) -> *mut PycPyObject {
    let items = ops::collect_iterable(unsafe { ptr_to_pyval_borrowed(o) });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(pyc_rt::heap::alloc(PycObj::Tuple(items)))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Fast(
    o: *mut PycPyObject,
    msg: *const c_char,
) -> *mut PycPyObject {
    let items = ops::collect_iterable(unsafe { ptr_to_pyval_borrowed(o) });
    if ops::has_exc() {
        if !msg.is_null() {
            ops::clear_exc();
            let s = unsafe { CStr::from_ptr(msg) }
                .to_string_lossy()
                .into_owned();
            let _ = pyc_rt::heap::raise_msg("TypeError", s);
        }
        return std::ptr::null_mut();
    }
    box_pyval(pyc_rt::heap::make_list(items))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Contains(
    seq: *mut PycPyObject,
    item: *mut PycPyObject,
) -> c_int {
    let ok = ops::py_contains(unsafe { ptr_to_pyval_borrowed(item) }, unsafe {
        ptr_to_pyval_borrowed(seq)
    });
    if ops::has_exc() { -1 } else { c_int::from(ok) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PySequence_Concat(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    let res = ops::py_binop(
        ops::BINOP_ADD,
        unsafe { ptr_to_pyval_borrowed(a) },
        unsafe { ptr_to_pyval_borrowed(b) },
    );
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_Check(o: *mut PycPyObject) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    let is_map = v.as_obj().is_some_and(|id| {
        pyc_rt::arena::with_obj(id, |obj| matches!(obj, PycObj::Dict(_))).unwrap_or(false)
    });
    c_int::from(is_map)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_Size(o: *mut PycPyObject) -> isize {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    ops::py_len(v).unwrap_or(-1) as isize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_GetItemString(
    o: *mut PycPyObject,
    key: *const c_char,
) -> *mut PycPyObject {
    if key.is_null() {
        return std::ptr::null_mut();
    }
    let ks = unsafe { CStr::from_ptr(key) }
        .to_string_lossy()
        .into_owned();
    let res = ops::py_getitem(
        unsafe { ptr_to_pyval_borrowed(o) },
        pyc_rt::heap::make_str(ks),
    );
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_SetItemString(
    o: *mut PycPyObject,
    key: *const c_char,
    val: *mut PycPyObject,
) -> c_int {
    if key.is_null() {
        return -1;
    }
    let ks = unsafe { CStr::from_ptr(key) }
        .to_string_lossy()
        .into_owned();
    ops::py_setitem(
        unsafe { ptr_to_pyval_borrowed(o) },
        pyc_rt::heap::make_str(ks),
        unsafe { ptr_to_pyval_borrowed(val) },
    );
    if ops::has_exc() { -1 } else { 0 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_HasKeyString(
    o: *mut PycPyObject,
    key: *const c_char,
) -> c_int {
    if key.is_null() {
        return 0;
    }
    let ks = unsafe { CStr::from_ptr(key) }
        .to_string_lossy()
        .into_owned();
    let ok = ops::py_contains(pyc_rt::heap::make_str(ks), unsafe {
        ptr_to_pyval_borrowed(o)
    });
    if ops::has_exc() {
        ops::clear_exc();
        0
    } else {
        c_int::from(ok)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_Keys(o: *mut PycPyObject) -> *mut PycPyObject {
    let m = ops::py_getattr(unsafe { ptr_to_pyval_borrowed(o) }, "keys");
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let view = ops::call_value(m, &[], &[]);
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let xs = ops::collect_iterable(view);
    box_pyval(pyc_rt::heap::make_list(xs))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_Values(o: *mut PycPyObject) -> *mut PycPyObject {
    let m = ops::py_getattr(unsafe { ptr_to_pyval_borrowed(o) }, "values");
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let view = ops::call_value(m, &[], &[]);
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let xs = ops::collect_iterable(view);
    box_pyval(pyc_rt::heap::make_list(xs))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMapping_Items(o: *mut PycPyObject) -> *mut PycPyObject {
    let m = ops::py_getattr(unsafe { ptr_to_pyval_borrowed(o) }, "items");
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let view = ops::call_value(m, &[], &[]);
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let xs = ops::collect_iterable(view);
    box_pyval(pyc_rt::heap::make_list(xs))
}

pub(super) fn num_bin(tag: u8, a: *mut PycPyObject, b: *mut PycPyObject) -> *mut PycPyObject {
    let res = ops::py_binop(tag, unsafe { ptr_to_pyval_borrowed(a) }, unsafe {
        ptr_to_pyval_borrowed(b)
    });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Add(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_ADD, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Subtract(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_SUB, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Multiply(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_MUL, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_TrueDivide(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_DIV, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_FloorDivide(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_FLOORDIV, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Remainder(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_MOD, a, b)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Power(
    a: *mut PycPyObject,
    b: *mut PycPyObject,
    _c: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(ops::BINOP_POW, a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Negative(a: *mut PycPyObject) -> *mut PycPyObject {
    let res = ops::py_unaryop(ops::UNARY_NEG, unsafe { ptr_to_pyval_borrowed(a) });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Positive(a: *mut PycPyObject) -> *mut PycPyObject {
    let res = ops::py_unaryop(ops::UNARY_POS, unsafe { ptr_to_pyval_borrowed(a) });
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Absolute(a: *mut PycPyObject) -> *mut PycPyObject {
    let abs_fn = with_rt(|rt| rt.builtins.get("abs").copied().unwrap_or(PyVal::NONE));
    let res = ops::call_value(abs_fn, &[unsafe { ptr_to_pyval_borrowed(a) }], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Long(a: *mut PycPyObject) -> *mut PycPyObject {
    let int_fn = with_rt(|rt| rt.builtins.get("int").copied().unwrap_or(PyVal::NONE));
    let res = ops::call_value(int_fn, &[unsafe { ptr_to_pyval_borrowed(a) }], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Float(a: *mut PycPyObject) -> *mut PycPyObject {
    let flt_fn = with_rt(|rt| rt.builtins.get("float").copied().unwrap_or(PyVal::NONE));
    let res = ops::call_value(flt_fn, &[unsafe { ptr_to_pyval_borrowed(a) }], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyNumber_Index(a: *mut PycPyObject) -> *mut PycPyObject {
    let v = unsafe { ptr_to_pyval_borrowed(a) };
    if pyc_rt::heap::as_i64(v).is_some() {
        return box_pyval(v);
    }
    let idx_m = ops::py_getattr(v, "__index__");
    if ops::has_exc() {
        ops::clear_exc();
        let _ = pyc_rt::heap::raise_msg("TypeError", "object cannot be interpreted as an integer");
        return std::ptr::null_mut();
    }
    let res = ops::call_value(idx_m, &[], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

// =========================================================================
// `PyUnicode_*`, `PyBytes_*`, `PyByteArray_*`, `PyMemoryView_*`, `PyStructSequence_*`
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_GetLength(o: *mut PycPyObject) -> isize {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    v.as_obj()
        .and_then(|id| {
            pyc_rt::arena::with_obj(id, |obj| match obj {
                PycObj::Str(s) => Some(s.char_len() as isize),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or(-1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_CompareWithASCIIString(
    uni: *mut PycPyObject,
    s: *const c_char,
) -> c_int {
    if s.is_null() {
        return -1;
    }
    let a = fmt::py_str(unsafe { ptr_to_pyval_borrowed(uni) });
    let b = unsafe { CStr::from_ptr(s) }.to_string_lossy();
    match a.as_str().cmp(b.as_ref()) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_Concat(
    left: *mut PycPyObject,
    right: *mut PycPyObject,
) -> *mut PycPyObject {
    num_bin(0, left, right)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_Join(
    sep: *mut PycPyObject,
    seq: *mut PycPyObject,
) -> *mut PycPyObject {
    let m = ops::py_getattr(unsafe { ptr_to_pyval_borrowed(sep) }, "join");
    if ops::has_exc() {
        return std::ptr::null_mut();
    }
    let res = ops::call_value(m, &[unsafe { ptr_to_pyval_borrowed(seq) }], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(res)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyUnicode_AsUTF8String(o: *mut PycPyObject) -> *mut PycPyObject {
    let s = fmt::py_str(unsafe { ptr_to_pyval_borrowed(o) });
    box_pyval(pyc_rt::heap::alloc(PycObj::Bytes(s.into_bytes())))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyBytes_FromString(s: *const c_char) -> *mut PycPyObject {
    if s.is_null() {
        return box_pyval(pyc_rt::heap::alloc(PycObj::Bytes(Vec::new())));
    }
    let bs = unsafe { CStr::from_ptr(s) }.to_bytes().to_vec();
    box_pyval(pyc_rt::heap::alloc(PycObj::Bytes(bs)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyBytes_Size(o: *mut PycPyObject) -> isize {
    let mut ptr: *mut c_char = std::ptr::null_mut();
    let mut len: isize = -1;
    if unsafe { crate::pyc_PyBytes_AsStringAndSize(o, &mut ptr, &mut len) } == 0 {
        len
    } else {
        -1
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyBytes_AsString(o: *mut PycPyObject) -> *mut c_char {
    let mut ptr: *mut c_char = std::ptr::null_mut();
    let mut len: isize = 0;
    if unsafe { crate::pyc_PyBytes_AsStringAndSize(o, &mut ptr, &mut len) } == 0 {
        ptr
    } else {
        std::ptr::null_mut()
    }
}

pub(super) struct ByteArrayPayload {
    pub(super) buf: Mutex<Vec<u8>>,
}

pub(super) fn extract_bytearray(v: PyVal) -> Option<Arc<ByteArrayPayload>> {
    let id = v.as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj {
            type_name, payload, ..
        } if type_name == "bytearray" => Arc::clone(&payload.0).downcast::<ByteArrayPayload>().ok(),
        _ => None,
    })
    .flatten()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyByteArray_FromStringAndSize(
    s: *const c_char,
    len: isize,
) -> *mut PycPyObject {
    let n = len.max(0) as usize;
    let data = if s.is_null() {
        vec![0u8; n]
    } else {
        unsafe { std::slice::from_raw_parts(s.cast::<u8>(), n) }.to_vec()
    };
    let ba = Arc::new(ByteArrayPayload {
        buf: Mutex::new(data),
    });
    let b1 = Arc::clone(&ba);
    let len_fn = make_fn("__len__", move |_, _| {
        pyc_rt::heap::make_int(b1.buf.lock().ok().map_or(0, |g| g.len()) as i64)
    });
    let b2 = Arc::clone(&ba);
    let bytes_fn = make_fn("__bytes__", move |_, _| {
        let cp = b2.buf.lock().ok().map(|g| g.clone()).unwrap_or_default();
        pyc_rt::heap::alloc(PycObj::Bytes(cp))
    });
    let b3 = Arc::clone(&ba);
    let getitem_fn = make_fn("__getitem__", move |args, _| {
        let Some(mut idx) = args.first().and_then(|&v| pyc_rt::heap::as_i64(v)) else {
            return pyc_rt::heap::raise_msg("TypeError", "bytearray indices must be integers");
        };
        let Ok(g) = b3.buf.lock() else {
            return PyVal::NONE;
        };
        if idx < 0 {
            idx += g.len() as i64;
        }
        if idx < 0 || (idx as usize) >= g.len() {
            return pyc_rt::heap::raise_msg("IndexError", "bytearray index out of range");
        }
        pyc_rt::heap::make_int(i64::from(g[idx as usize]))
    });
    let b4 = Arc::clone(&ba);
    let setitem_fn = make_fn("__setitem__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let Some(mut idx) = pyc_rt::heap::as_i64(args[0]) else {
            return pyc_rt::heap::raise_msg("TypeError", "bytearray indices must be integers");
        };
        let Some(val) = pyc_rt::heap::as_i64(args[1]) else {
            return pyc_rt::heap::raise_msg("TypeError", "an integer is required");
        };
        if let Ok(mut g) = b4.buf.lock() {
            if idx < 0 {
                idx += g.len() as i64;
            }
            if idx < 0 || (idx as usize) >= g.len() {
                return pyc_rt::heap::raise_msg("IndexError", "bytearray index out of range");
            }
            g[idx as usize] = val as u8;
        }
        PyVal::NONE
    });
    let obj = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: "bytearray".to_owned(),
            attrs: vec![
                ("__len__".to_owned(), len_fn),
                ("__bytes__".to_owned(), bytes_fn),
                ("__getitem__".to_owned(), getitem_fn),
                ("__setitem__".to_owned(), setitem_fn),
            ],
            payload: NativePayload(ba),
        })
    });
    box_pyval(obj)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyByteArray_Size(o: *mut PycPyObject) -> isize {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    extract_bytearray(v)
        .and_then(|ba| ba.buf.lock().ok().map(|g| g.len() as isize))
        .unwrap_or(-1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyByteArray_AsString(o: *mut PycPyObject) -> *mut c_char {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    extract_bytearray(v)
        .and_then(|ba| {
            ba.buf
                .lock()
                .ok()
                .map(|mut g| g.as_mut_ptr().cast::<c_char>())
        })
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyByteArray_Resize(o: *mut PycPyObject, new_len: isize) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    let Some(ba) = extract_bytearray(v) else {
        return -1;
    };
    if new_len < 0 {
        return -1;
    }
    if let Ok(mut g) = ba.buf.lock() {
        g.resize(new_len as usize, 0);
        return 0;
    }
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMemoryView_FromObject(base: *mut PycPyObject) -> *mut PycPyObject {
    let v = unsafe { ptr_to_pyval_borrowed(base) };
    let mv = call_memoryview(&[v], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(mv)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyMemoryView_FromMemory(
    mem: *mut c_char,
    size: isize,
    flags: c_int,
) -> *mut PycPyObject {
    let len = size.max(0) as usize;
    let bytes_copy = if !mem.is_null() && len > 0 {
        unsafe { std::slice::from_raw_parts(mem.cast::<u8>(), len) }.to_vec()
    } else {
        Vec::new()
    };
    let readonly = (flags & 0x0200) == 0; // PyBUF_WRITE = 0x200
    let view = PyBufferView {
        ptr: mem as usize,
        len,
        itemsize: 1,
        ndim: 1,
        format: "B".to_owned(),
        shape: vec![len as isize],
        strides: vec![1],
        suboffsets: Vec::new(),
        readonly,
        bytes_copy,
    };
    let mv_holder = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: "memoryview".to_owned(),
            attrs: Vec::new(),
            payload: NativePayload(Arc::new(view)),
        })
    });
    let mv = call_memoryview(&[mv_holder], &[]);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(mv)
    }
}

// `PyStructSequence_*`
#[derive(Debug)]
#[repr(C)]
pub struct PycStructSequenceField {
    pub name: *const c_char,
    pub doc: *const c_char,
}

#[derive(Debug)]
#[repr(C)]
pub struct PycStructSequenceDesc {
    pub name: *const c_char,
    pub doc: *const c_char,
    pub fields: *mut PycStructSequenceField,
    pub n_in_sequence: c_int,
}

pub(super) struct StructSeqSchema {
    pub(super) name: String,
    pub(super) fields: Vec<String>,
    pub(super) n_in_seq: usize,
}

pub(super) struct StructSeqInst {
    pub(super) schema: Arc<StructSeqSchema>,
    pub(super) slots: Mutex<Vec<PyVal>>,
}

impl Drop for StructSeqInst {
    fn drop(&mut self) {
        if let Ok(mut g) = self.slots.lock() {
            for v in g.drain(..) {
                dec_ref(v);
            }
        }
    }
}

pub(super) fn struct_seq_schemas() -> &'static Mutex<FxHashMap<usize, Arc<StructSeqSchema>>> {
    static TBL: OnceLock<Mutex<FxHashMap<usize, Arc<StructSeqSchema>>>> = OnceLock::new();
    TBL.get_or_init(|| Mutex::new(FxHashMap::default()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyStructSequence_NewType(
    desc: *mut PycStructSequenceDesc,
) -> *mut PycPyTypeObject {
    if desc.is_null() {
        return std::ptr::null_mut();
    }
    let name = if unsafe { (*desc).name.is_null() } {
        "structseq".to_owned()
    } else {
        unsafe { CStr::from_ptr((*desc).name) }
            .to_string_lossy()
            .into_owned()
    };
    let mut fields = Vec::new();
    let mut fp = unsafe { (*desc).fields };
    while !fp.is_null() && unsafe { !(*fp).name.is_null() } {
        fields.push(
            unsafe { CStr::from_ptr((*fp).name) }
                .to_string_lossy()
                .into_owned(),
        );
        fp = unsafe { fp.add(1) };
    }
    let n_in_seq = unsafe { (*desc).n_in_sequence.max(0) as usize }.min(fields.len());
    let name_c = CString::new(name.as_str()).unwrap_or_default().into_raw();
    let ty = Box::into_raw(Box::new(PycPyTypeObject {
        ob_base: PycPyVarObject {
            ob_base: PycPyObject {
                ob_refcnt: 1,
                ob_type: std::ptr::null_mut(),
            },
            ob_size: 0,
        },
        tp_name: name_c,
        tp_basicsize: std::mem::size_of::<PycPyObject>() as isize,
        tp_itemsize: 0,
        tp_dealloc: None,
        tp_repr: None,
        tp_as_number: std::ptr::null_mut(),
        tp_as_sequence: std::ptr::null_mut(),
        tp_as_mapping: std::ptr::null_mut(),
        tp_str: None,
        tp_as_buffer: std::ptr::null_mut(),
        tp_flags: 0,
        tp_doc: std::ptr::null(),
        tp_methods: std::ptr::null_mut(),
        tp_init: None,
        tp_alloc: None,
        tp_new: None,
        tp_free: None,
        tp_members: std::ptr::null_mut(),
        tp_getset: std::ptr::null_mut(),
        tp_call: None,
        tp_iter: None,
        tp_iternext: None,
        tp_richcompare: None,
        tp_hash: None,
    }));
    if let Ok(mut g) = struct_seq_schemas().lock() {
        g.insert(
            ty as usize,
            Arc::new(StructSeqSchema {
                name,
                fields,
                n_in_seq,
            }),
        );
    }
    register_custom_type_ptr(ty as usize);
    ty
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyStructSequence_New(ty: *mut PycPyTypeObject) -> *mut PycPyObject {
    let schema = struct_seq_schemas()
        .lock()
        .ok()
        .and_then(|g| g.get(&(ty as usize)).cloned())
        .unwrap_or_else(|| {
            Arc::new(StructSeqSchema {
                name: "structseq".to_owned(),
                fields: Vec::new(),
                n_in_seq: 0,
            })
        });
    let inst = Arc::new(StructSeqInst {
        slots: Mutex::new(vec![PyVal::NONE; schema.fields.len()]),
        schema: Arc::clone(&schema),
    });
    let i1 = Arc::clone(&inst);
    let getattr = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if let Some(pos) = i1.schema.fields.iter().position(|f| f == &attr) {
            return i1
                .slots
                .lock()
                .ok()
                .and_then(|g| g.get(pos).copied())
                .unwrap_or(PyVal::NONE);
        }
        pyc_rt::heap::raise_msg(
            "AttributeError",
            format!("'{}' has no attribute '{attr}'", i1.schema.name),
        )
    });
    let i2 = Arc::clone(&inst);
    let getitem = make_fn("__getitem__", move |args, _| {
        let Some(mut idx) = args.first().and_then(|&v| pyc_rt::heap::as_i64(v)) else {
            return pyc_rt::heap::raise_msg("TypeError", "indices must be integers");
        };
        let n = i2.schema.n_in_seq as i64;
        if idx < 0 {
            idx += n;
        }
        if idx < 0 || idx >= n {
            return pyc_rt::heap::raise_msg("IndexError", "tuple index out of range");
        }
        i2.slots
            .lock()
            .ok()
            .and_then(|g| g.get(idx as usize).copied())
            .unwrap_or(PyVal::NONE)
    });
    let i3 = Arc::clone(&inst);
    let len_fn = make_fn("__len__", move |_, _| {
        pyc_rt::heap::make_int(i3.schema.n_in_seq as i64)
    });
    let i4 = Arc::clone(&inst);
    let iter_fn = make_fn("__iter__", move |_, _| {
        let vs = i4
            .slots
            .lock()
            .ok()
            .map(|g| g[..i4.schema.n_in_seq.min(g.len())].to_vec())
            .unwrap_or_default();
        ops::py_get_iter(pyc_rt::heap::alloc(PycObj::Tuple(vs)))
    });
    let i5 = Arc::clone(&inst);
    let repr_fn = make_fn("__repr__", move |_, _| {
        let parts: Vec<String> = i5
            .slots
            .lock()
            .ok()
            .map(|g| {
                i5.schema
                    .fields
                    .iter()
                    .take(i5.schema.n_in_seq)
                    .enumerate()
                    .map(|(idx, f)| {
                        let v = g.get(idx).copied().unwrap_or(PyVal::NONE);
                        format!("{f}={}", fmt::py_repr(v))
                    })
                    .collect()
            })
            .unwrap_or_default();
        pyc_rt::heap::make_str(format!("{}({})", i5.schema.name, parts.join(", ")))
    });
    let obj = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: schema.name.clone(),
            attrs: vec![
                ("__getattr__".to_owned(), getattr),
                ("__getitem__".to_owned(), getitem),
                ("__len__".to_owned(), len_fn),
                ("__iter__".to_owned(), iter_fn),
                ("__repr__".to_owned(), repr_fn),
            ],
            payload: NativePayload(inst),
        })
    });
    box_pyval(obj)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyStructSequence_SetItem(
    seq: *mut PycPyObject,
    pos: isize,
    val: *mut PycPyObject,
) {
    let sv = unsafe { ptr_to_pyval_borrowed(seq) };
    let v = unsafe { ptr_to_pyval_owned(val) };
    if let Some(id) = sv.as_obj()
        && let Some(inst) = pyc_rt::arena::with_obj(id, |o| match o {
            PycObj::NativeObj { payload, .. } => {
                Arc::clone(&payload.0).downcast::<StructSeqInst>().ok()
            }
            _ => None,
        })
        .flatten()
        && let Ok(mut g) = inst.slots.lock()
        && pos >= 0
        && (pos as usize) < g.len()
    {
        inc_ref(v);
        let old = std::mem::replace(&mut g[pos as usize], v);
        dec_ref(old);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyStructSequence_GetItem(
    seq: *mut PycPyObject,
    pos: isize,
) -> *mut PycPyObject {
    let sv = unsafe { ptr_to_pyval_borrowed(seq) };
    if let Some(id) = sv.as_obj()
        && let Some(inst) = pyc_rt::arena::with_obj(id, |o| match o {
            PycObj::NativeObj { payload, .. } => {
                Arc::clone(&payload.0).downcast::<StructSeqInst>().ok()
            }
            _ => None,
        })
        .flatten()
        && let Ok(g) = inst.slots.lock()
        && pos >= 0
        && (pos as usize) < g.len()
    {
        return make_borrowed(g[pos as usize]);
    }
    pyc_Py_None()
}
