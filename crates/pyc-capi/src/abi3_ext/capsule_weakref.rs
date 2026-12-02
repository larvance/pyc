//! `PyCapsule_*`, DLPack capsules, and `PyWeakref_*` Stable ABI functions.

#[allow(unused_imports)]
use super::*;

// =========================================================================
// `PyCapsule_*` (with real destructor execution on Drop!)
// =========================================================================

pub type CapsuleDestructor = unsafe extern "C" fn(*mut PycPyObject);

pub(super) struct CapsulePayload {
    pub(super) ptr: Mutex<usize>,
    pub(super) name: Mutex<Option<CString>>,
    pub(super) context: Mutex<usize>,
    pub(super) destructor: Option<CapsuleDestructor>,
}

pub(super) type DtorCapsuleEntry = (usize, Option<CString>, usize);

pub(super) fn dtor_capsules() -> &'static Mutex<FxHashMap<usize, DtorCapsuleEntry>> {
    static TBL: OnceLock<Mutex<FxHashMap<usize, DtorCapsuleEntry>>> = OnceLock::new();
    TBL.get_or_init(|| Mutex::new(FxHashMap::default()))
}

impl Drop for CapsulePayload {
    fn drop(&mut self) {
        if let Some(dtor) = self.destructor {
            let p_val = self.ptr.lock().ok().map_or(0, |g| *g);
            if p_val != 0 {
                // Re-entrancy-safe: never touch `with_rt_mut` during Drop (may run under global RT lock).
                let name_c = self.name.lock().ok().and_then(|g| g.clone());
                let ctx_val = self.context.lock().ok().map_or(0, |g| *g);
                let mut dummy = PycPyObject {
                    ob_refcnt: 1,
                    ob_type: std::ptr::null_mut(),
                };
                let daddr = (&raw mut dummy) as usize;
                if let Ok(mut g) = dtor_capsules().lock() {
                    g.insert(daddr, (p_val, name_c, ctx_val));
                }
                unsafe { dtor(&raw mut dummy) };
                if let Ok(mut g) = dtor_capsules().lock() {
                    g.remove(&daddr);
                }
            }
        }
    }
}

pub(super) fn extract_capsule(v: PyVal) -> Option<Arc<CapsulePayload>> {
    let id = v.as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj {
            type_name, payload, ..
        } if type_name == "PyCapsule" => Arc::clone(&payload.0).downcast::<CapsulePayload>().ok(),
        _ => None,
    })
    .flatten()
}

pub(super) fn extract_dlpack_capsule(
    v: PyVal,
) -> Option<Arc<pyc_rt::dlpack::DlPackCapsulePayload>> {
    let id = v.as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj {
            type_name, payload, ..
        } if type_name == "PyCapsule" => Arc::clone(&payload.0)
            .downcast::<pyc_rt::dlpack::DlPackCapsulePayload>()
            .ok(),
        _ => None,
    })
    .flatten()
}

/// Hook registered with `pyc_rt::dlpack` so `from_dlpack()` consumes clean-room C-API `"dltensor"` capsules.
pub(crate) fn consume_capi_dlpack_capsule(cap: PyVal) -> Option<usize> {
    let payload = extract_capsule(cap)?;
    let mut name_g = payload.name.lock().ok()?;
    let is_dltensor = name_g.as_ref().is_some_and(|c| c.to_bytes() == b"dltensor");
    if !is_dltensor {
        return None;
    }
    let ptr_addr = payload.ptr.lock().ok().map_or(0, |g| *g);
    if ptr_addr == 0 {
        return None;
    }
    *name_g = CString::new("used_dltensor").ok();
    Some(ptr_addr)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_New(
    pointer: *mut c_void,
    name: *const c_char,
    destructor: Option<CapsuleDestructor>,
) -> *mut PycPyObject {
    if pointer.is_null() {
        let _ = pyc_rt::heap::raise_msg("ValueError", "PyCapsule_New called with null pointer");
        return std::ptr::null_mut();
    }
    let cname = if name.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(name) }.to_owned())
    };
    let repr_name = cname.as_ref().map_or_else(
        || "NULL".to_owned(),
        |c| format!("\"{}\"", c.to_string_lossy()),
    );
    let repr_s = format!("<capsule object {repr_name}>");
    let repr_fn = make_fn("__repr__", move |_, _| {
        pyc_rt::heap::make_str(repr_s.clone())
    });
    let obj = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: "PyCapsule".to_owned(),
            attrs: vec![("__repr__".to_owned(), repr_fn)],
            payload: NativePayload(Arc::new(CapsulePayload {
                ptr: Mutex::new(pointer as usize),
                name: Mutex::new(cname),
                context: Mutex::new(0),
                destructor,
            })),
        })
    });
    let boxed = box_pyval(obj);
    dec_ref(obj);
    boxed
}

pub(super) fn capsule_name_matches_opt(stored: Option<&CString>, name: *const c_char) -> bool {
    match (stored, name.is_null()) {
        (None, true) => true,
        (Some(s), false) => s.as_c_str() == unsafe { CStr::from_ptr(name) },
        _ => false,
    }
}

pub(super) fn capsule_name_matches(cap: &CapsulePayload, name: *const c_char) -> bool {
    let stored = cap.name.lock().ok().and_then(|g| g.clone());
    capsule_name_matches_opt(stored.as_ref(), name)
}

pub(super) fn dlpack_name_matches(
    cap: &pyc_rt::dlpack::DlPackCapsulePayload,
    name: *const c_char,
) -> bool {
    let stored = cap.name.lock().ok().map(|g| g.clone()).unwrap_or_default();
    if name.is_null() {
        stored.is_empty()
    } else {
        unsafe { CStr::from_ptr(name) }.to_bytes() == stored.as_bytes()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_GetPointer(
    capsule: *mut PycPyObject,
    name: *const c_char,
) -> *mut c_void {
    if let Ok(g) = dtor_capsules().lock()
        && let Some((p_val, stored_name, _)) = g.get(&(capsule as usize))
    {
        if capsule_name_matches_opt(stored_name.as_ref(), name) {
            return *p_val as *mut c_void;
        }
        return std::ptr::null_mut();
    }
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    if let Some(dlcap) = extract_dlpack_capsule(v) {
        if !dlpack_name_matches(&dlcap, name) {
            let _ = pyc_rt::heap::raise_msg(
                "ValueError",
                "PyCapsule_GetPointer called with incorrect name",
            );
            return std::ptr::null_mut();
        }
        return dlcap.managed.lock().ok().map_or(0, |g| *g) as *mut c_void;
    }
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_GetPointer called with invalid PyCapsule object",
        );
        return std::ptr::null_mut();
    };
    if !capsule_name_matches(&cap, name) {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_GetPointer called with incorrect name",
        );
        return std::ptr::null_mut();
    }
    cap.ptr.lock().ok().map_or(0, |g| *g) as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_GetName(capsule: *mut PycPyObject) -> *const c_char {
    if let Ok(g) = dtor_capsules().lock()
        && let Some((_, stored_name, _)) = g.get(&(capsule as usize))
    {
        return stored_name
            .as_ref()
            .map_or(std::ptr::null(), |c| c.as_ptr());
    }
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    if let Some(dlcap) = extract_dlpack_capsule(v) {
        let name_s = dlcap
            .name
            .lock()
            .ok()
            .map(|g| g.clone())
            .unwrap_or_default();
        if name_s.is_empty() {
            return std::ptr::null();
        }
        if name_s == "dltensor" {
            return c"dltensor".as_ptr();
        }
        if name_s == "used_dltensor" {
            return c"used_dltensor".as_ptr();
        }
        static DL_NAME_POOL: OnceLock<Mutex<Vec<CString>>> = OnceLock::new();
        let pool = DL_NAME_POOL.get_or_init(|| Mutex::new(Vec::new()));
        if let Ok(cs) = CString::new(name_s)
            && let Ok(mut g) = pool.lock()
        {
            g.push(cs);
            return g.last().map_or(std::ptr::null(), |c| c.as_ptr());
        }
        return std::ptr::null();
    }
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_GetName called with invalid PyCapsule object",
        );
        return std::ptr::null();
    };
    let Ok(g) = cap.name.lock() else {
        return std::ptr::null();
    };
    g.as_ref().map_or(std::ptr::null(), |c| c.as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_SetName(
    capsule: *mut PycPyObject,
    name: *const c_char,
) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    if let Some(dlcap) = extract_dlpack_capsule(v) {
        let new_name = if name.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        if let Ok(mut g) = dlcap.name.lock() {
            *g = new_name;
            return 0;
        }
        return -1;
    }
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_SetName called with invalid PyCapsule object",
        );
        return -1;
    };
    let cname = if name.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(name) }.to_owned())
    };
    if let Ok(mut g) = cap.name.lock() {
        *g = cname;
        return 0;
    }
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_GetContext(capsule: *mut PycPyObject) -> *mut c_void {
    if let Ok(g) = dtor_capsules().lock()
        && let Some((_, _, ctx_val)) = g.get(&(capsule as usize))
    {
        return *ctx_val as *mut c_void;
    }
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_GetContext called with invalid PyCapsule object",
        );
        return std::ptr::null_mut();
    };
    cap.context.lock().ok().map_or(0, |g| *g) as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_SetContext(
    capsule: *mut PycPyObject,
    context: *mut c_void,
) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_SetContext called with invalid PyCapsule object",
        );
        return -1;
    };
    if let Ok(mut g) = cap.context.lock() {
        *g = context as usize;
        return 0;
    }
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_SetPointer(
    capsule: *mut PycPyObject,
    pointer: *mut c_void,
) -> c_int {
    if pointer.is_null() {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_SetPointer called with null pointer",
        );
        return -1;
    }
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    if let Some(dlcap) = extract_dlpack_capsule(v) {
        if let Ok(mut g) = dlcap.managed.lock() {
            *g = pointer as usize;
            return 0;
        }
        return -1;
    }
    let Some(cap) = extract_capsule(v) else {
        let _ = pyc_rt::heap::raise_msg(
            "ValueError",
            "PyCapsule_SetPointer called with invalid PyCapsule object",
        );
        return -1;
    };
    if let Ok(mut g) = cap.ptr.lock() {
        *g = pointer as usize;
        return 0;
    }
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_IsValid(
    capsule: *mut PycPyObject,
    name: *const c_char,
) -> c_int {
    if let Ok(g) = dtor_capsules().lock()
        && let Some((p_val, stored_name, _)) = g.get(&(capsule as usize))
    {
        return c_int::from(*p_val != 0 && capsule_name_matches_opt(stored_name.as_ref(), name));
    }
    let v = unsafe { ptr_to_pyval_borrowed(capsule) };
    if let Some(dlcap) = extract_dlpack_capsule(v) {
        let valid_ptr = dlcap.managed.lock().ok().is_some_and(|g| *g != 0);
        return c_int::from(valid_ptr && dlpack_name_matches(&dlcap, name));
    }
    let Some(cap) = extract_capsule(v) else {
        return 0;
    };
    let valid_ptr = cap.ptr.lock().ok().is_some_and(|g| *g != 0);
    c_int::from(valid_ptr && capsule_name_matches(&cap, name))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyCapsule_CheckExact(o: *mut PycPyObject) -> c_int {
    let v = unsafe { ptr_to_pyval_borrowed(o) };
    c_int::from(extract_capsule(v).is_some() || extract_dlpack_capsule(v).is_some())
}

// =========================================================================
// `PyWeakref_*`
// =========================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyWeakref_NewRef(
    ob: *mut PycPyObject,
    _callback: *mut PycPyObject,
) -> *mut PycPyObject {
    let target = unsafe { ptr_to_pyval_borrowed(ob) };
    let wr = pyc_rt::gc::make_weakref(target);
    if ops::has_exc() {
        std::ptr::null_mut()
    } else {
        box_pyval(wr)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyWeakref_GetRef(
    wr: *mut PycPyObject,
    pobj: *mut *mut PycPyObject,
) -> c_int {
    if pobj.is_null() {
        return -1;
    }
    let wr_v = unsafe { ptr_to_pyval_borrowed(wr) };
    let target = ops::call_value(wr_v, &[], &[]);
    if ops::has_exc() {
        unsafe { *pobj = std::ptr::null_mut() };
        return -1;
    }
    if target.is_none() {
        unsafe { *pobj = std::ptr::null_mut() };
        0
    } else {
        unsafe { *pobj = box_pyval(target) };
        1
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyc_PyWeakref_GetObject(wr: *mut PycPyObject) -> *mut PycPyObject {
    let wr_v = unsafe { ptr_to_pyval_borrowed(wr) };
    let target = ops::call_value(wr_v, &[], &[]);
    if ops::has_exc() {
        ops::clear_exc();
        return pyc_Py_None();
    }
    if target.is_none() {
        pyc_Py_None()
    } else {
        make_borrowed(target)
    }
}
