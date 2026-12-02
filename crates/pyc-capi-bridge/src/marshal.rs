//! CPython/PyVal bidirectional marshalling, exception translation, and fast call.

#[allow(unused_imports)]
use super::*;

pub(super) fn extract_foreign_ptr(v: PyVal) -> Option<usize> {
    let id = v.as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj { payload, .. } => Arc::clone(&payload.0)
            .downcast::<ForeignHandle>()
            .ok()
            .map(|h| h.ptr),
        _ => None,
    })
    .flatten()
}

pub(super) unsafe fn read_py_unicode(api: &CPyApi, obj: *mut CPythonObject) -> Option<String> {
    let mut len: isize = 0;
    let p = unsafe { (api.unicode_as_utf8)(obj, &mut len) };
    if p.is_null() {
        unsafe { (api.err_clear)() };
        return None;
    }
    let slice = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len.max(0) as usize) };
    Some(String::from_utf8_lossy(slice).into_owned())
}

/// Translates any active CPython exception into the matching `pyc-rt` exception (preserving
/// custom C-extension exception types on `_foreign_exc_type` so `except ext.MyError:` works!).
pub(super) unsafe fn translate_cpy_exception(api: &'static CPyApi) -> PyVal {
    if unsafe { (api.err_occurred)() }.is_null() {
        return PyVal::NONE;
    }
    let mut ptype: *mut CPythonObject = std::ptr::null_mut();
    let mut pvalue: *mut CPythonObject = std::ptr::null_mut();
    let mut ptb: *mut CPythonObject = std::ptr::null_mut();
    unsafe {
        (api.err_fetch)(&mut ptype, &mut pvalue, &mut ptb);
        (api.err_normalize)(&mut ptype, &mut pvalue, &mut ptb);
    }

    let mut exc_name = "RuntimeError".to_owned();
    if !ptype.is_null() {
        let name_obj = unsafe { (api.getattr_str)(ptype, c"__name__".as_ptr()) };
        if !name_obj.is_null() {
            if let Some(s) = unsafe { read_py_unicode(api, name_obj) } {
                exc_name = s;
            }
            unsafe { (api.dec_ref)(name_obj) };
        }
    }
    let mut msg = String::new();
    if !pvalue.is_null() {
        let str_obj = unsafe { (api.obj_str)(pvalue) };
        if !str_obj.is_null() {
            if let Some(s) = unsafe { read_py_unicode(api, str_obj) } {
                msg = s;
            }
            unsafe { (api.dec_ref)(str_obj) };
        }
    }
    let foreign_ptype = if !ptype.is_null() {
        // Transfer ownership of `ptype` ref into `ForeignPyObj`.
        Some(wrap_foreign_pyobj(api, ptype))
    } else {
        None
    };
    unsafe {
        if !pvalue.is_null() {
            (api.dec_ref)(pvalue);
        }
        if !ptb.is_null() {
            (api.dec_ref)(ptb);
        }
        (api.err_clear)();
    }

    let exc_cls = with_rt(|rt| {
        rt.exc_classes
            .get(&exc_name)
            .or_else(|| rt.exc_classes.get("Exception"))
            .copied()
            .unwrap_or(PyVal::NONE)
    });
    let mut exc =
        pyc_rt::heap::PyException::new(exc_cls, exc_name, vec![pyc_rt::heap::make_str(msg)], None);
    if let Some(fty) = foreign_ptype {
        exc.extra_attrs.push(("_foreign_exc_type".to_owned(), fty));
    }
    let exc_val = pyc_rt::heap::alloc(PycObj::Exception(exc));
    ops::raise_val(Some(exc_val));
    PyVal::NONE
}

/// Trampoline allowing CPython C extensions to call directly back into `pyc` functions!
pub(super) unsafe extern "C" fn pyc_callback_trampoline(
    self_cap: *mut CPythonObject,
    args_tup: *mut CPythonObject,
    kwargs_dict: *mut CPythonObject,
) -> *mut CPythonObject {
    let Some(api) = CPY_API.get().and_then(Option::as_ref) else {
        return std::ptr::null_mut();
    };
    let raw_bits = unsafe { (api.capsule_get_ptr)(self_cap, c"pyc_cb".as_ptr()) } as u64;
    let callee = PyVal::from_bits(raw_bits);

    let mut pos = Vec::new();
    if !args_tup.is_null() {
        let n = unsafe { (api.tuple_size)(args_tup) }.max(0);
        for i in 0..n {
            let item = unsafe { (api.tuple_get)(args_tup, i) };
            unsafe { (api.inc_ref)(item) };
            pos.push(unsafe { cpy_to_pyval_owned(api, item) });
        }
    }
    let mut kw = Vec::new();
    if !kwargs_dict.is_null() {
        let mut ppos: isize = 0;
        let mut k: *mut CPythonObject = std::ptr::null_mut();
        let mut v: *mut CPythonObject = std::ptr::null_mut();
        while unsafe { (api.dict_next)(kwargs_dict, &mut ppos, &mut k, &mut v) } != 0 {
            let kname = unsafe { read_py_unicode(api, k) }.unwrap_or_default();
            unsafe { (api.inc_ref)(v) };
            let pv = unsafe { cpy_to_pyval_owned(api, v) };
            kw.push((kname, pv));
        }
    }

    let res = ops::call_value(callee, &pos, &kw);
    if ops::has_exc() {
        let exc = ops::get_exc();
        let ename = exc
            .as_obj()
            .and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PycObj::Exception(e) => Some(e.type_name.clone()),
                    _ => None,
                })
                .flatten()
            })
            .unwrap_or_else(|| "RuntimeError".to_owned());
        let emsg = fmt::py_str(exc);
        ops::clear_exc();
        let exc_cls = unsafe {
            match ename.as_str() {
                "ValueError" => *api.exc_value_error,
                "TypeError" => *api.exc_type_error,
                "KeyError" => *api.exc_key_error,
                "IndexError" => *api.exc_index_error,
                "AttributeError" => *api.exc_attr_error,
                "BufferError" => *api.exc_buffer_error,
                "Exception" => *api.exc_exception,
                _ => *api.exc_runtime_error,
            }
        };
        let cmsg = CString::new(emsg).unwrap_or_default();
        unsafe { (api.err_set_string)(exc_cls, cmsg.as_ptr()) };
        return std::ptr::null_mut();
    }
    unsafe { pyval_to_cpy(api, res) }
}

/// Returns a CPython helper `lambda cb: (lambda *a, **kw: cb(*a, **kw))` so Python methods placed on
/// a CPython subclass of a C-extension type are genuine CPython `FunctionType` descriptors!
pub(super) unsafe fn get_method_wrapper_factory(api: &'static CPyApi) -> *mut CPythonObject {
    let addr = *METHOD_WRAPPER_FACTORY.get_or_init(|| {
        if api.eval_builtins.is_null() {
            return 0;
        }
        let expr = "lambda cb: (lambda *a, **kw: cb(*a, **kw))";
        let s = unsafe { (api.unicode_from_str)(expr.as_ptr().cast(), expr.len() as isize) };
        let g = unsafe { (api.dict_new)() };
        let tup = unsafe { (api.tuple_new)(2) };
        unsafe {
            (api.tuple_set)(tup, 0, s);
            (api.tuple_set)(tup, 1, g);
        }
        let factory = unsafe { (api.call_obj)(api.eval_builtins, tup, std::ptr::null_mut()) };
        unsafe { (api.dec_ref)(tup) };
        if factory.is_null() {
            unsafe { (api.err_clear)() };
            0
        } else {
            factory as usize
        }
    });
    addr as *mut CPythonObject
}

/// Converts a `pyc` [`PyVal`] into a new owned CPython `*mut CPythonObject`.
pub(super) unsafe fn pyval_to_cpy(api: &'static CPyApi, v: PyVal) -> *mut CPythonObject {
    if v.is_none() {
        unsafe { (api.inc_ref)(api.py_none) };
        return api.py_none;
    }
    if let Some(b) = v.as_bool() {
        let p = if b { api.py_true } else { api.py_false };
        unsafe { (api.inc_ref)(p) };
        return p;
    }
    if let Some(i) = v.as_inline_int() {
        return unsafe { (api.long_from_ll)(i) };
    }
    if let Some(f) = v.as_float() {
        return unsafe { (api.float_from_f64)(f) };
    }
    if let Some(fptr) = extract_foreign_ptr(v) {
        let p = fptr as *mut CPythonObject;
        unsafe { (api.inc_ref)(p) };
        return p;
    }

    enum Snap {
        BigInt(String),
        Str(String),
        Bytes(Vec<u8>),
        List(Vec<PyVal>),
        Tuple(Vec<PyVal>),
        Dict(Vec<(PyVal, PyVal)>),
        Set(Vec<PyVal>),
        Slice(Option<i64>, Option<i64>, Option<i64>),
        BuiltinClass(String),
        MemViewBytes(Vec<u8>),
        Callable(PyVal),
        Fallback,
    }

    let snap = (|| {
        let Some(id) = v.as_obj() else {
            return Snap::Fallback;
        };
        if pyc_rt::arena::with_obj(id, |o| matches!(o, PycObj::List(_))).unwrap_or(false) {
            return Snap::List(pyc_rt::heap::list_to_vals(id).unwrap_or_default());
        }
        pyc_rt::arena::with_obj(id, |o| match o {
            PycObj::BigInt(bi) => Snap::BigInt(bi.to_string()),
            PycObj::Str(s) => Snap::Str(s.to_owned_string()),
            PycObj::Bytes(b) => Snap::Bytes(b.clone()),
            PycObj::Tuple(xs) => Snap::Tuple(xs.clone()),
            PycObj::Dict(d) => Snap::Dict(d.pairs_vec()),
            PycObj::Set(s) => Snap::Set(s.items_vec()),
            PycObj::Slice { start, stop, step } => Snap::Slice(*start, *stop, *step),
            PycObj::Class(c) => Snap::BuiltinClass(c.name.clone()),
            PycObj::NativeObj {
                type_name, payload, ..
            } if type_name == "memoryview" => {
                if let Some(mv) = payload.0.downcast_ref::<PyBufferView>() {
                    Snap::MemViewBytes(mv.bytes_copy.clone())
                } else {
                    Snap::Fallback
                }
            }
            PycObj::Func(_)
            | PycObj::NativeFn { .. }
            | PycObj::BuiltinFn(_)
            | PycObj::BoundMethod { .. } => Snap::Callable(v),
            _ => Snap::Fallback,
        })
        .unwrap_or(Snap::Fallback)
    })();

    match snap {
        Snap::BigInt(s) => {
            let cs = CString::new(s).unwrap_or_default();
            unsafe { (api.long_from_str)(cs.as_ptr(), std::ptr::null_mut(), 10) }
        }
        Snap::Str(s) => unsafe { (api.unicode_from_str)(s.as_ptr().cast(), s.len() as isize) },
        Snap::Bytes(b) => unsafe { (api.bytes_from_str)(b.as_ptr().cast(), b.len() as isize) },
        Snap::List(xs) => {
            let lst = unsafe { (api.list_new)(xs.len() as isize) };
            for (i, item) in xs.into_iter().enumerate() {
                let citem = unsafe { pyval_to_cpy(api, item) };
                unsafe { (api.list_set)(lst, i as isize, citem) };
            }
            lst
        }
        Snap::Tuple(xs) => {
            let tup = unsafe { (api.tuple_new)(xs.len() as isize) };
            for (i, item) in xs.into_iter().enumerate() {
                let citem = unsafe { pyval_to_cpy(api, item) };
                unsafe { (api.tuple_set)(tup, i as isize, citem) };
            }
            tup
        }
        Snap::Dict(ps) => {
            let d = unsafe { (api.dict_new)() };
            for (k, val) in ps {
                let ck = unsafe { pyval_to_cpy(api, k) };
                let cv = unsafe { pyval_to_cpy(api, val) };
                unsafe {
                    (api.dict_set)(d, ck, cv);
                    (api.dec_ref)(ck);
                    (api.dec_ref)(cv);
                }
            }
            d
        }
        Snap::Set(xs) => {
            let s = unsafe { (api.set_new)(std::ptr::null_mut()) };
            for item in xs {
                let ci = unsafe { pyval_to_cpy(api, item) };
                unsafe {
                    let _ = (api.set_add)(s, ci);
                    (api.dec_ref)(ci);
                }
            }
            s
        }
        Snap::Slice(start, stop, step) => {
            let s0 = start.map_or_else(
                || {
                    unsafe { (api.inc_ref)(api.py_none) };
                    api.py_none
                },
                |n| unsafe { (api.long_from_ll)(n) },
            );
            let s1 = stop.map_or_else(
                || {
                    unsafe { (api.inc_ref)(api.py_none) };
                    api.py_none
                },
                |n| unsafe { (api.long_from_ll)(n) },
            );
            let s2 = step.map_or_else(
                || {
                    unsafe { (api.inc_ref)(api.py_none) };
                    api.py_none
                },
                |n| unsafe { (api.long_from_ll)(n) },
            );
            let sl = unsafe { (api.slice_new)(s0, s1, s2) };
            unsafe {
                (api.dec_ref)(s0);
                (api.dec_ref)(s1);
                (api.dec_ref)(s2);
            }
            sl
        }
        Snap::BuiltinClass(name) => {
            let ty_ptr = unsafe {
                match name.as_str() {
                    "object" => api.type_base_object,
                    "type" => api.type_type,
                    "int" => api.type_long,
                    "bool" => api.type_bool,
                    "float" => api.type_float,
                    "str" => api.type_unicode,
                    "bytes" => api.type_bytes,
                    "list" => api.type_list,
                    "tuple" => api.type_tuple,
                    "dict" => api.type_dict,
                    "Exception" => *api.exc_exception,
                    "ValueError" => *api.exc_value_error,
                    "TypeError" => *api.exc_type_error,
                    "RuntimeError" => *api.exc_runtime_error,
                    "KeyError" => *api.exc_key_error,
                    "IndexError" => *api.exc_index_error,
                    "AttributeError" => *api.exc_attr_error,
                    "BufferError" => *api.exc_buffer_error,
                    _ => std::ptr::null_mut(),
                }
            };
            if !ty_ptr.is_null() {
                unsafe { (api.inc_ref)(ty_ptr) };
                return ty_ptr;
            }
            let s = fmt::py_str(v);
            unsafe { (api.unicode_from_str)(s.as_ptr().cast(), s.len() as isize) }
        }
        Snap::MemViewBytes(bs) => {
            let b_obj = unsafe { (api.bytes_from_str)(bs.as_ptr().cast(), bs.len() as isize) };
            let mv = unsafe { (api.memview_from_obj)(b_obj) };
            unsafe { (api.dec_ref)(b_obj) };
            mv
        }
        Snap::Callable(cb) => {
            inc_ref(cb);
            let cap =
                unsafe { (api.capsule_new)(cb.to_bits() as *mut c_void, c"pyc_cb".as_ptr(), None) };
            let func = unsafe { (api.cfunc_new_ex)(&PYC_CB_METHOD_DEF, cap, std::ptr::null_mut()) };
            unsafe { (api.dec_ref)(cap) };
            func
        }
        Snap::Fallback => {
            let s = fmt::py_str(v);
            unsafe { (api.unicode_from_str)(s.as_ptr().cast(), s.len() as isize) }
        }
    }
}

/// Converts an OWNED CPython `*mut CPythonObject` into a [`PyVal`] (always consumes `ptr`'s refcount).
pub(super) unsafe fn cpy_to_pyval_owned(api: &'static CPyApi, ptr: *mut CPythonObject) -> PyVal {
    if ptr.is_null() {
        return unsafe { translate_cpy_exception(api) };
    }
    if ptr == api.py_none {
        unsafe { (api.dec_ref)(ptr) };
        return PyVal::NONE;
    }
    if ptr == api.py_true {
        unsafe { (api.dec_ref)(ptr) };
        return PyVal::TRUE;
    }
    if ptr == api.py_false {
        unsafe { (api.dec_ref)(ptr) };
        return PyVal::FALSE;
    }

    let ty = unsafe { (api.obj_type)(ptr) };
    let ret = if ty == api.type_bool {
        let t = unsafe { (api.obj_is_true)(ptr) } != 0;
        Some(PyVal::from_bool(t))
    } else if ty == api.type_long {
        let mut overflow: c_int = 0;
        let v = unsafe { (api.long_as_ll_overflow)(ptr, &mut overflow) };
        if overflow == 0 && unsafe { (api.err_occurred)() }.is_null() {
            Some(pyc_rt::heap::make_int(v))
        } else {
            unsafe { (api.err_clear)() };
            let s_obj = unsafe { (api.obj_str)(ptr) };
            let txt = if s_obj.is_null() {
                "0".to_owned()
            } else {
                let s = unsafe { read_py_unicode(api, s_obj) }.unwrap_or_else(|| "0".to_owned());
                unsafe { (api.dec_ref)(s_obj) };
                s
            };
            Some(PyVal::from_bits(unsafe {
                pyc_rt::ffi::pyc_rt_const_bigint(txt.as_ptr(), txt.len())
            }))
        }
    } else if ty == api.type_float {
        let f = unsafe { (api.float_as_f64)(ptr) };
        Some(PyVal::from_float(f))
    } else if ty == api.type_unicode {
        let s = unsafe { read_py_unicode(api, ptr) }.unwrap_or_default();
        Some(pyc_rt::heap::make_str(s))
    } else if ty == api.type_bytes {
        let mut buf: *mut c_char = std::ptr::null_mut();
        let mut len: isize = 0;
        let vec = if unsafe { (api.bytes_as_str)(ptr, &mut buf, &mut len) } == 0 && !buf.is_null() {
            unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), len.max(0) as usize) }.to_vec()
        } else {
            unsafe { (api.err_clear)() };
            Vec::new()
        };
        Some(pyc_rt::heap::alloc(PycObj::Bytes(vec)))
    } else if ty == api.type_list {
        let n = unsafe { (api.list_size)(ptr) }.max(0);
        let mut items = Vec::with_capacity(n as usize);
        for i in 0..n {
            let it = unsafe { (api.list_get)(ptr, i) };
            unsafe { (api.inc_ref)(it) };
            items.push(unsafe { cpy_to_pyval_owned(api, it) });
        }
        Some(pyc_rt::heap::make_list(items))
    } else if ty == api.type_tuple {
        let n = unsafe { (api.tuple_size)(ptr) }.max(0);
        let mut items = Vec::with_capacity(n as usize);
        for i in 0..n {
            let it = unsafe { (api.tuple_get)(ptr, i) };
            unsafe { (api.inc_ref)(it) };
            items.push(unsafe { cpy_to_pyval_owned(api, it) });
        }
        Some(pyc_rt::heap::alloc(PycObj::Tuple(items)))
    } else if ty == api.type_dict {
        let mut pos: isize = 0;
        let mut k: *mut CPythonObject = std::ptr::null_mut();
        let mut v: *mut CPythonObject = std::ptr::null_mut();
        let mut pairs = Vec::new();
        while unsafe { (api.dict_next)(ptr, &mut pos, &mut k, &mut v) } != 0 {
            unsafe {
                (api.inc_ref)(k);
                (api.inc_ref)(v);
            }
            let pk = unsafe { cpy_to_pyval_owned(api, k) };
            let pv = unsafe { cpy_to_pyval_owned(api, v) };
            pairs.push((pk, pv));
        }
        Some(pyc_rt::dict_storage::alloc_dict_from_pairs(pairs))
    } else {
        None
    };

    unsafe { (api.dec_ref)(ty) };
    if let Some(v) = ret {
        unsafe { (api.dec_ref)(ptr) };
        return v;
    }

    // Wrap non-primitive CPython object in identity-preserving `ForeignPyObj`!
    wrap_foreign_pyobj(api, ptr)
}

/// Calls a CPython callable using PEP 590 `PyObject_Vectorcall` fast path (avoiding heap tuple/dict
/// allocations on hot calls!), falling back to `PyObject_Call` when unavailable.
pub(super) unsafe fn call_cpy_fast(
    api: &'static CPyApi,
    callee: *mut CPythonObject,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> *mut CPythonObject {
    if let Some(vcall) = api.vectorcall {
        let total = args.len() + kw.len();
        let mut stack_buf: [*mut CPythonObject; 8] = [std::ptr::null_mut(); 8];
        let mut heap_buf: Vec<*mut CPythonObject> = Vec::new();
        let slice: &mut [*mut CPythonObject] = if total <= 8 {
            &mut stack_buf[..total]
        } else {
            heap_buf.resize(total, std::ptr::null_mut());
            &mut heap_buf[..total]
        };
        for (i, &a) in args.iter().enumerate() {
            slice[i] = unsafe { pyval_to_cpy(api, a) };
        }
        let kwnames = if kw.is_empty() {
            std::ptr::null_mut()
        } else {
            let kt = unsafe { (api.tuple_new)(kw.len() as isize) };
            for (j, (k, v)) in kw.iter().enumerate() {
                let ck = unsafe { (api.unicode_from_str)(k.as_ptr().cast(), k.len() as isize) };
                unsafe { (api.tuple_set)(kt, j as isize, ck) };
                slice[args.len() + j] = unsafe { pyval_to_cpy(api, *v) };
            }
            kt
        };
        let res = unsafe {
            vcall(
                callee,
                if total == 0 {
                    std::ptr::null()
                } else {
                    slice.as_ptr()
                },
                args.len(),
                kwnames,
            )
        };
        for &p in slice.iter() {
            if !p.is_null() {
                unsafe { (api.dec_ref)(p) };
            }
        }
        if !kwnames.is_null() {
            unsafe { (api.dec_ref)(kwnames) };
        }
        return res;
    }

    let tup = unsafe { (api.tuple_new)(args.len() as isize) };
    for (i, &a) in args.iter().enumerate() {
        let ca = unsafe { pyval_to_cpy(api, a) };
        unsafe { (api.tuple_set)(tup, i as isize, ca) };
    }
    let kw_ptr = if kw.is_empty() {
        std::ptr::null_mut()
    } else {
        let d = unsafe { (api.dict_new)() };
        for (k, v) in kw {
            let ck = unsafe { (api.unicode_from_str)(k.as_ptr().cast(), k.len() as isize) };
            let cv = unsafe { pyval_to_cpy(api, *v) };
            unsafe {
                (api.dict_set)(d, ck, cv);
                (api.dec_ref)(ck);
                (api.dec_ref)(cv);
            }
        }
        d
    };
    let res = unsafe { (api.call_obj)(callee, tup, kw_ptr) };
    unsafe {
        (api.dec_ref)(tup);
        if !kw_ptr.is_null() {
            (api.dec_ref)(kw_ptr);
        }
    }
    res
}
