//! Isolated dynamic FFI shim for `ctypes` / `_ctypes` via `dlopen` + `libffi.so.8`.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use pyc_rt::fmt;
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_bytes_exact, as_f64, as_i64, collect_seq, extract_payload, make_fn, make_module,
    make_native_obj, make_native_obj_with, py_bytes_val, py_int_val, py_str_val, raise_exc,
};

const RTLD_LAZY: c_int = 1;
// x86_64 SysV ABI: FFI_UNIX64 = 2 = FFI_DEFAULT_ABI.
const FFI_DEFAULT_ABI: c_int = 2;
const FFI_OK: c_int = 0;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[repr(C)]
struct FfiCif {
    _opaque: [u64; 16],
}

type FfiPrepCifFn =
    unsafe extern "C" fn(*mut FfiCif, c_int, c_uint, *mut c_void, *mut *mut c_void) -> c_int;
type FfiCallFn = unsafe extern "C" fn(*mut FfiCif, *mut c_void, *mut c_void, *mut *mut c_void);

struct LibFfiApi {
    prep_cif: FfiPrepCifFn,
    call: FfiCallFn,
    ty_void: *mut c_void,
    ty_sint8: *mut c_void,
    ty_uint8: *mut c_void,
    ty_sint16: *mut c_void,
    ty_uint16: *mut c_void,
    ty_sint32: *mut c_void,
    ty_uint32: *mut c_void,
    ty_sint64: *mut c_void,
    ty_uint64: *mut c_void,
    ty_float: *mut c_void,
    ty_double: *mut c_void,
    ty_pointer: *mut c_void,
}

unsafe impl Send for LibFfiApi {}
unsafe impl Sync for LibFfiApi {}

static LIBFFI: OnceLock<Option<LibFfiApi>> = OnceLock::new();

fn load_libffi() -> Option<&'static LibFfiApi> {
    LIBFFI
        .get_or_init(|| unsafe {
            let mut h = dlopen(c"libffi.so.8".as_ptr(), RTLD_LAZY);
            if h.is_null() {
                h = dlopen(c"libffi.so.7".as_ptr(), RTLD_LAZY);
            }
            if h.is_null() {
                h = dlopen(c"libffi.so".as_ptr(), RTLD_LAZY);
            }
            if h.is_null() {
                return None;
            }
            let sym = |name: &CStr| -> Option<*mut c_void> {
                let p = dlsym(h, name.as_ptr());
                if p.is_null() { None } else { Some(p) }
            };
            Some(LibFfiApi {
                prep_cif: std::mem::transmute::<*mut c_void, FfiPrepCifFn>(sym(c"ffi_prep_cif")?),
                call: std::mem::transmute::<*mut c_void, FfiCallFn>(sym(c"ffi_call")?),
                ty_void: sym(c"ffi_type_void")?,
                ty_sint8: sym(c"ffi_type_sint8")?,
                ty_uint8: sym(c"ffi_type_uint8")?,
                ty_sint16: sym(c"ffi_type_sint16")?,
                ty_uint16: sym(c"ffi_type_uint16")?,
                ty_sint32: sym(c"ffi_type_sint32")?,
                ty_uint32: sym(c"ffi_type_uint32")?,
                ty_sint64: sym(c"ffi_type_sint64")?,
                ty_uint64: sym(c"ffi_type_uint64")?,
                ty_float: sym(c"ffi_type_float")?,
                ty_double: sym(c"ffi_type_double")?,
                ty_pointer: sym(c"ffi_type_pointer")?,
            })
        })
        .as_ref()
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum CTypeKind {
    Void,
    Bool,
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float,
    Double,
    CharP,
    VoidP,
}

impl CTypeKind {
    fn size_bytes(self) -> usize {
        match self {
            Self::Void => 0,
            Self::Bool | Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float => 4,
            Self::Int64 | Self::UInt64 | Self::Double | Self::CharP | Self::VoidP => 8,
        }
    }

    fn ffi_type(self, api: &LibFfiApi) -> *mut c_void {
        match self {
            Self::Void => api.ty_void,
            Self::Bool | Self::UInt8 => api.ty_uint8,
            Self::Int8 => api.ty_sint8,
            Self::Int16 => api.ty_sint16,
            Self::UInt16 => api.ty_uint16,
            Self::Int32 => api.ty_sint32,
            Self::UInt32 => api.ty_uint32,
            Self::Int64 => api.ty_sint64,
            Self::UInt64 => api.ty_uint64,
            Self::Float => api.ty_float,
            Self::Double => api.ty_double,
            Self::CharP | Self::VoidP => api.ty_pointer,
        }
    }
}

#[derive(Clone, Debug)]
struct CTypeTag(CTypeKind);

#[derive(Clone, Debug)]
struct CValueBox {
    kind: CTypeKind,
    data: Arc<Mutex<Vec<u8>>>,
}

fn make_c_value_obj(kind: CTypeKind, init_bytes: Vec<u8>) -> PyVal {
    let data = Arc::new(Mutex::new(init_bytes));
    let d1 = Arc::clone(&data);
    let ga = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if attr != "value" {
            return raise_exc(
                "AttributeError",
                format!("c_value has no attribute '{attr}'"),
            );
        }
        let Ok(g) = d1.lock() else {
            return PyVal::NONE;
        };
        bytes_to_py(kind, &g)
    });
    make_native_obj_with(
        "c_value",
        vec![("__getattr__".to_owned(), ga)],
        CValueBox { kind, data },
    )
}

fn bytes_to_py(kind: CTypeKind, b: &[u8]) -> PyVal {
    match kind {
        CTypeKind::Void => PyVal::NONE,
        CTypeKind::Bool => PyVal::from_bool(b.first().copied().unwrap_or(0) != 0),
        CTypeKind::Int8 => py_int_val(i64::from(b.first().copied().unwrap_or(0) as i8)),
        CTypeKind::UInt8 => py_int_val(i64::from(b.first().copied().unwrap_or(0))),
        CTypeKind::Int16 => {
            let arr: [u8; 2] = b.get(..2).and_then(|s| s.try_into().ok()).unwrap_or([0; 2]);
            py_int_val(i64::from(i16::from_ne_bytes(arr)))
        }
        CTypeKind::UInt16 => {
            let arr: [u8; 2] = b.get(..2).and_then(|s| s.try_into().ok()).unwrap_or([0; 2]);
            py_int_val(i64::from(u16::from_ne_bytes(arr)))
        }
        CTypeKind::Int32 => {
            let arr: [u8; 4] = b.get(..4).and_then(|s| s.try_into().ok()).unwrap_or([0; 4]);
            py_int_val(i64::from(i32::from_ne_bytes(arr)))
        }
        CTypeKind::UInt32 => {
            let arr: [u8; 4] = b.get(..4).and_then(|s| s.try_into().ok()).unwrap_or([0; 4]);
            py_int_val(i64::from(u32::from_ne_bytes(arr)))
        }
        CTypeKind::Int64 => {
            let arr: [u8; 8] = b.get(..8).and_then(|s| s.try_into().ok()).unwrap_or([0; 8]);
            py_int_val(i64::from_ne_bytes(arr))
        }
        CTypeKind::UInt64 | CTypeKind::VoidP => {
            let arr: [u8; 8] = b.get(..8).and_then(|s| s.try_into().ok()).unwrap_or([0; 8]);
            py_int_val(u64::from_ne_bytes(arr) as i64)
        }
        CTypeKind::Float => {
            let arr: [u8; 4] = b.get(..4).and_then(|s| s.try_into().ok()).unwrap_or([0; 4]);
            PyVal::from_float(f64::from(f32::from_ne_bytes(arr)))
        }
        CTypeKind::Double => {
            let arr: [u8; 8] = b.get(..8).and_then(|s| s.try_into().ok()).unwrap_or([0; 8]);
            PyVal::from_float(f64::from_ne_bytes(arr))
        }
        CTypeKind::CharP => {
            let trimmed = match b.iter().position(|&x| x == 0) {
                Some(z) => b[..z].to_vec(),
                None => b.to_vec(),
            };
            py_bytes_val(trimmed)
        }
    }
}

fn py_to_storage(kind: CTypeKind, val: PyVal, keepalive_cstrs: &mut Vec<CString>) -> [u8; 8] {
    let mut slot = [0u8; 8];
    // Unwrap `CValueBox` if caller passed `c_double(3.14)` directly.
    let v = if let Some(cbox) = extract_payload::<CValueBox>(val) {
        if let Ok(g) = cbox.data.lock() {
            bytes_to_py(cbox.kind, &g)
        } else {
            val
        }
    } else {
        val
    };
    match kind {
        CTypeKind::Void => {}
        CTypeKind::Bool => slot[0] = u8::from(ops::py_truthy(v)),
        CTypeKind::Int8 => slot[0] = (as_i64(v).unwrap_or(0) as i8) as u8,
        CTypeKind::UInt8 => slot[0] = as_i64(v).unwrap_or(0) as u8,
        CTypeKind::Int16 => {
            slot[..2].copy_from_slice(&(as_i64(v).unwrap_or(0) as i16).to_ne_bytes())
        }
        CTypeKind::UInt16 => {
            slot[..2].copy_from_slice(&(as_i64(v).unwrap_or(0) as u16).to_ne_bytes())
        }
        CTypeKind::Int32 => {
            slot[..4].copy_from_slice(&(as_i64(v).unwrap_or(0) as i32).to_ne_bytes())
        }
        CTypeKind::UInt32 => {
            slot[..4].copy_from_slice(&(as_i64(v).unwrap_or(0) as u32).to_ne_bytes())
        }
        CTypeKind::Int64 => slot.copy_from_slice(&as_i64(v).unwrap_or(0).to_ne_bytes()),
        CTypeKind::UInt64 | CTypeKind::VoidP => {
            let n = if v.is_none() {
                0u64
            } else {
                as_i64(v).unwrap_or(0) as u64
            };
            slot.copy_from_slice(&n.to_ne_bytes());
        }
        CTypeKind::Float => {
            slot[..4].copy_from_slice(&(as_f64(v).unwrap_or(0.0) as f32).to_ne_bytes())
        }
        CTypeKind::Double => slot.copy_from_slice(&as_f64(v).unwrap_or(0.0).to_ne_bytes()),
        CTypeKind::CharP => {
            if v.is_none() {
                slot.copy_from_slice(&0usize.to_ne_bytes());
            } else {
                let raw = as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes());
                let cstr = CString::new(raw).unwrap_or_default();
                let ptr = cstr.as_ptr() as usize;
                keepalive_cstrs.push(cstr);
                slot.copy_from_slice(&ptr.to_ne_bytes());
            }
        }
    }
    slot
}

fn make_ctype_ctor(name: &str, kind: CTypeKind) -> PyVal {
    let call_fn = make_fn(name, move |args, _| {
        let v = args.first().copied().unwrap_or(PyVal::NONE);
        if kind == CTypeKind::CharP {
            let raw = if v.is_none() {
                Vec::new()
            } else {
                as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes())
            };
            return make_c_value_obj(kind, raw);
        }
        let mut keep = Vec::new();
        let slot = py_to_storage(kind, v, &mut keep);
        let sz = kind.size_bytes().max(1);
        make_c_value_obj(kind, slot[..sz].to_vec())
    });
    make_native_obj_with(name, vec![("__call__".to_owned(), call_fn)], CTypeTag(kind))
}

fn kind_from_py_type(v: PyVal) -> CTypeKind {
    if v.is_none() {
        return CTypeKind::Void;
    }
    extract_payload::<CTypeTag>(v).map_or(CTypeKind::Int32, |t| t.0)
}

struct CFuncPtrState {
    sym_ptr: usize,
    argtypes: Option<Vec<CTypeKind>>,
    restype: CTypeKind,
}

fn make_cfunc_obj(sym_name: String, sym_ptr: usize) -> PyVal {
    let state = Arc::new(Mutex::new(CFuncPtrState {
        sym_ptr,
        argtypes: None,
        restype: CTypeKind::Int32,
    }));
    let self_holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sh = Arc::clone(&self_holder);
    let st1 = Arc::clone(&state);

    let call_sync = make_fn(&sym_name, move |args, _| {
        let Some(api) = load_libffi() else {
            return raise_exc("RuntimeError", "libffi.so.8 not available");
        };
        if let Some(self_v) = sh.lock().ok().and_then(|g| *g) {
            let at = pyc_rt::heap::with_rt(|_rt| {
                self_v.as_obj().and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        pyc_rt::heap::PyObject::NativeObj { attrs, .. } => {
                            attrs.iter().find(|(k, _)| k == "argtypes").map(|(_, v)| *v)
                        }
                        _ => None,
                    }))
                    .flatten()
                })
            });
            let rtv = pyc_rt::heap::with_rt(|_rt| {
                self_v.as_obj().and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        pyc_rt::heap::PyObject::NativeObj { attrs, .. } => {
                            attrs.iter().find(|(k, _)| k == "restype").map(|(_, v)| *v)
                        }
                        _ => None,
                    }))
                    .flatten()
                })
            });
            if let Ok(mut g) = st1.lock() {
                if let Some(atv) = at {
                    if atv.is_none() {
                        g.argtypes = None;
                    } else {
                        let items = collect_seq(atv);
                        g.argtypes = Some(items.into_iter().map(kind_from_py_type).collect());
                    }
                }
                if let Some(rv) = rtv {
                    g.restype = kind_from_py_type(rv);
                }
            }
        }

        let (fn_ptr, arg_kinds, ret_kind) = {
            let Ok(g) = st1.lock() else {
                return raise_exc("RuntimeError", "ctypes lock poisoned");
            };
            let ak = match &g.argtypes {
                Some(ts) => ts.clone(),
                None => args
                    .iter()
                    .map(|&a| {
                        if let Some(cb) = extract_payload::<CValueBox>(a) {
                            cb.kind
                        } else if a.is_float() {
                            CTypeKind::Double
                        } else if as_bytes_exact(a).is_some() {
                            CTypeKind::CharP
                        } else {
                            CTypeKind::Int32
                        }
                    })
                    .collect(),
            };
            (g.sym_ptr, ak, g.restype)
        };
        if arg_kinds.len() != args.len() {
            return raise_exc(
                "TypeError",
                format!(
                    "ctypes function expects {} arguments, got {}",
                    arg_kinds.len(),
                    args.len()
                ),
            );
        }

        let mut keep_cstrs: Vec<CString> = Vec::new();
        let mut storages: Vec<[u8; 8]> = arg_kinds
            .iter()
            .zip(args.iter())
            .map(|(&k, &a)| py_to_storage(k, a, &mut keep_cstrs))
            .collect();
        let mut ffi_arg_types: Vec<*mut c_void> =
            arg_kinds.iter().map(|&k| k.ffi_type(api)).collect();
        let mut arg_ptrs: Vec<*mut c_void> = storages
            .iter_mut()
            .map(|s| s.as_mut_ptr().cast::<c_void>())
            .collect();
        let mut cif = FfiCif {
            _opaque: [0u64; 16],
        };
        let mut ret_slot = [0u8; 16];

        unsafe {
            let rc = (api.prep_cif)(
                &mut cif,
                FFI_DEFAULT_ABI,
                arg_kinds.len() as c_uint,
                ret_kind.ffi_type(api),
                if ffi_arg_types.is_empty() {
                    std::ptr::null_mut()
                } else {
                    ffi_arg_types.as_mut_ptr()
                },
            );
            if rc != FFI_OK {
                return raise_exc("RuntimeError", format!("ffi_prep_cif failed ({rc})"));
            }
            (api.call)(
                &mut cif,
                fn_ptr as *mut c_void,
                ret_slot.as_mut_ptr().cast::<c_void>(),
                if arg_ptrs.is_empty() {
                    std::ptr::null_mut()
                } else {
                    arg_ptrs.as_mut_ptr()
                },
            );
        }

        match ret_kind {
            CTypeKind::CharP => {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&ret_slot[..8]);
                let p = usize::from_ne_bytes(arr) as *const c_char;
                if p.is_null() {
                    PyVal::NONE
                } else {
                    let bytes = unsafe { CStr::from_ptr(p) }.to_bytes().to_vec();
                    py_bytes_val(bytes)
                }
            }
            other => bytes_to_py(other, &ret_slot),
        }
    });

    let obj = make_native_obj("_FuncPtr", vec![("__call__".to_owned(), call_sync)]);
    if let Ok(mut g) = self_holder.lock() {
        *g = Some(obj);
    }
    obj
}

pub(crate) fn build_ctypes_module(name: &str) -> PyVal {
    let cdll_ctor = make_fn("CDLL", |args, _| {
        let lib_name = args
            .first()
            .filter(|v| !v.is_none())
            .map(|&v| fmt::py_str(v));
        let handle = unsafe {
            match &lib_name {
                None => dlopen(std::ptr::null(), RTLD_LAZY),
                Some(s) => {
                    let Ok(cs) = CString::new(s.as_str()) else {
                        return raise_exc("OSError", "invalid library path");
                    };
                    dlopen(cs.as_ptr(), RTLD_LAZY)
                }
            }
        };
        if handle.is_null() {
            let err = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "dlopen failed".to_owned()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return raise_exc("OSError", err);
        }
        let h_addr = handle as usize;
        let sym_cache: Arc<Mutex<Vec<(String, PyVal)>>> = Arc::new(Mutex::new(Vec::new()));
        let dyn_ga = make_fn("__getattr__", move |ga_args, _| {
            let sym_name = ga_args
                .first()
                .map_or_else(String::new, |&v| fmt::py_str(v));
            if let Ok(g) = sym_cache.lock()
                && let Some((_, cached)) = g.iter().find(|(k, _)| k == &sym_name)
            {
                return *cached;
            }
            let Ok(cs) = CString::new(sym_name.as_str()) else {
                return raise_exc("AttributeError", sym_name);
            };
            let ptr = unsafe { dlsym(h_addr as *mut c_void, cs.as_ptr()) };
            if ptr.is_null() {
                return raise_exc("AttributeError", format!("undefined symbol: {sym_name}"));
            }
            let fobj = make_cfunc_obj(sym_name.clone(), ptr as usize);
            pyc_rt::heap::inc_ref(fobj);
            if let Ok(mut g) = sym_cache.lock() {
                g.push((sym_name, fobj));
            }
            fobj
        });
        make_native_obj(
            "CDLL",
            vec![
                ("_name".to_owned(), py_str_val(lib_name.unwrap_or_default())),
                ("_handle".to_owned(), py_int_val(h_addr as i64)),
                ("__getattr__".to_owned(), dyn_ga),
            ],
        )
    });

    let sizeof_fn = make_fn("sizeof", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "sizeof() requires 1 argument");
        };
        if let Some(tag) = extract_payload::<CTypeTag>(v) {
            return py_int_val(tag.0.size_bytes() as i64);
        }
        if let Some(cbox) = extract_payload::<CValueBox>(v) {
            return py_int_val(cbox.data.lock().map_or(0, |g| g.len() as i64));
        }
        raise_exc("TypeError", "this type has no size")
    });

    let create_str_buf = make_fn("create_string_buffer", |args, _| {
        let Some(&first) = args.first() else {
            return raise_exc("TypeError", "create_string_buffer() requires 1 argument");
        };
        let bytes = if let Some(n) = as_i64(first) {
            vec![0u8; n.max(0) as usize]
        } else {
            let mut b = as_bytes_exact(first).unwrap_or_else(|| fmt::py_str(first).into_bytes());
            b.push(0);
            b
        };
        make_c_value_obj(CTypeKind::CharP, bytes)
    });

    make_module(
        name,
        vec![
            ("CDLL".to_owned(), cdll_ctor),
            (
                "c_bool".to_owned(),
                make_ctype_ctor("c_bool", CTypeKind::Bool),
            ),
            (
                "c_byte".to_owned(),
                make_ctype_ctor("c_byte", CTypeKind::Int8),
            ),
            (
                "c_ubyte".to_owned(),
                make_ctype_ctor("c_ubyte", CTypeKind::UInt8),
            ),
            (
                "c_short".to_owned(),
                make_ctype_ctor("c_short", CTypeKind::Int16),
            ),
            (
                "c_ushort".to_owned(),
                make_ctype_ctor("c_ushort", CTypeKind::UInt16),
            ),
            (
                "c_int".to_owned(),
                make_ctype_ctor("c_int", CTypeKind::Int32),
            ),
            (
                "c_uint".to_owned(),
                make_ctype_ctor("c_uint", CTypeKind::UInt32),
            ),
            (
                "c_int32".to_owned(),
                make_ctype_ctor("c_int32", CTypeKind::Int32),
            ),
            (
                "c_uint32".to_owned(),
                make_ctype_ctor("c_uint32", CTypeKind::UInt32),
            ),
            (
                "c_long".to_owned(),
                make_ctype_ctor("c_long", CTypeKind::Int64),
            ),
            (
                "c_ulong".to_owned(),
                make_ctype_ctor("c_ulong", CTypeKind::UInt64),
            ),
            (
                "c_int64".to_owned(),
                make_ctype_ctor("c_int64", CTypeKind::Int64),
            ),
            (
                "c_uint64".to_owned(),
                make_ctype_ctor("c_uint64", CTypeKind::UInt64),
            ),
            (
                "c_size_t".to_owned(),
                make_ctype_ctor("c_size_t", CTypeKind::UInt64),
            ),
            (
                "c_float".to_owned(),
                make_ctype_ctor("c_float", CTypeKind::Float),
            ),
            (
                "c_double".to_owned(),
                make_ctype_ctor("c_double", CTypeKind::Double),
            ),
            (
                "c_char_p".to_owned(),
                make_ctype_ctor("c_char_p", CTypeKind::CharP),
            ),
            (
                "c_void_p".to_owned(),
                make_ctype_ctor("c_void_p", CTypeKind::VoidP),
            ),
            ("sizeof".to_owned(), sizeof_fn),
            ("create_string_buffer".to_owned(), create_str_buf),
        ],
    )
}
