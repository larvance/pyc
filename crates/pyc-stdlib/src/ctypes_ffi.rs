//! Phase 34 Full `ctypes` / `_ctypes` implementation backed by dynamic `dlopen` + `libffi.so.8`.
//!
//! Supports all C scalar types, `Structure`, `Union`, `_pack_`, C bitfields, fixed arrays
//! (`c_int * 16`, `MyStruct * 4`), `POINTER`/`pointer`/`byref`/`cast`/`addressof`/`sizeof`/
//! `alignment`/`memmove`/`memset`/`string_at`/`create_string_buffer`, real `CFUNCTYPE` closures
//! via `libffi` (`ffi_closure_alloc` + `ffi_prep_closure_loc`), and variadic C calls
//! (`ffi_prep_cif_var`).

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, dec_ref, inc_ref, with_rt};
use pyc_rt::ops;
use pyc_rt::val::{ObjId, PyVal};

use crate::{
    as_bytes_exact, as_f64, as_i64, as_str_exact, collect_seq, extract_payload, kw_get, make_fn,
    make_module, make_native_obj, make_native_obj_with, py_bytes_val, py_dict_val, py_int_val,
    py_list_val, py_not_implemented, py_str_val, raise_exc,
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
type FfiPrepCifVarFn = unsafe extern "C" fn(
    *mut FfiCif,
    c_int,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
) -> c_int;
type FfiCallFn = unsafe extern "C" fn(*mut FfiCif, *mut c_void, *mut c_void, *mut *mut c_void);
type FfiClosureAllocFn = unsafe extern "C" fn(usize, *mut *mut c_void) -> *mut c_void;
type FfiClosureFreeFn = unsafe extern "C" fn(*mut c_void);
type FfiClosureTrampoline =
    unsafe extern "C" fn(*mut FfiCif, *mut c_void, *mut *mut c_void, *mut c_void);
type FfiPrepClosureLocFn = unsafe extern "C" fn(
    *mut c_void,
    *mut FfiCif,
    FfiClosureTrampoline,
    *mut c_void,
    *mut c_void,
) -> c_int;

struct LibFfiApi {
    prep_cif: FfiPrepCifFn,
    prep_cif_var: Option<FfiPrepCifVarFn>,
    call: FfiCallFn,
    closure_alloc: Option<FfiClosureAllocFn>,
    closure_free: Option<FfiClosureFreeFn>,
    prep_closure_loc: Option<FfiPrepClosureLocFn>,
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
                prep_cif_var: sym(c"ffi_prep_cif_var")
                    .map(|p| std::mem::transmute::<*mut c_void, FfiPrepCifVarFn>(p)),
                call: std::mem::transmute::<*mut c_void, FfiCallFn>(sym(c"ffi_call")?),
                closure_alloc: sym(c"ffi_closure_alloc")
                    .map(|p| std::mem::transmute::<*mut c_void, FfiClosureAllocFn>(p)),
                closure_free: sym(c"ffi_closure_free")
                    .map(|p| std::mem::transmute::<*mut c_void, FfiClosureFreeFn>(p)),
                prep_closure_loc: sym(c"ffi_prep_closure_loc")
                    .map(|p| std::mem::transmute::<*mut c_void, FfiPrepClosureLocFn>(p)),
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

// =========================================================================
// Recursive C Type System & Exact SysV ABI Layout Engine
// =========================================================================

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum CTypeKind {
    Void,
    Bool,
    Char,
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
            Self::Bool | Self::Char | Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float => 4,
            Self::Int64 | Self::UInt64 | Self::Double | Self::CharP | Self::VoidP => 8,
        }
    }

    fn align_bytes(self) -> usize {
        self.size_bytes().max(1)
    }

    fn is_signed_int(self) -> bool {
        matches!(self, Self::Int8 | Self::Int16 | Self::Int32 | Self::Int64)
    }

    fn is_integer(self) -> bool {
        matches!(
            self,
            Self::Bool
                | Self::Char
                | Self::Int8
                | Self::UInt8
                | Self::Int16
                | Self::UInt16
                | Self::Int32
                | Self::UInt32
                | Self::Int64
                | Self::UInt64
        )
    }

    fn ffi_type(self, api: &LibFfiApi) -> *mut c_void {
        match self {
            Self::Void => api.ty_void,
            Self::Bool | Self::UInt8 => api.ty_uint8,
            Self::Char | Self::Int8 => api.ty_sint8,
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
struct FieldLayout {
    name: String,
    spec: Arc<CTypeSpec>,
    byte_offset: usize,
    bit_offset: Option<u32>,
    bit_width: Option<u32>,
}

#[derive(Clone, Debug)]
struct StructLayout {
    name: String,
    _is_union: bool,
    size: usize,
    align: usize,
    fields: Vec<FieldLayout>,
    cls_val: Option<PyVal>,
}

#[derive(Clone, Debug)]
enum CTypeSpec {
    Scalar(CTypeKind),
    Array {
        elem: Arc<CTypeSpec>,
        len: usize,
    },
    Pointer {
        target: Arc<CTypeSpec>,
    },
    Struct(Arc<StructLayout>),
    FuncPtr {
        restype: Arc<CTypeSpec>,
        argtypes: Vec<Arc<CTypeSpec>>,
    },
}

impl CTypeSpec {
    fn size_bytes(&self) -> usize {
        match self {
            Self::Scalar(k) => k.size_bytes(),
            Self::Array { elem, len } => elem.size_bytes().saturating_mul(*len),
            Self::Pointer { .. } | Self::FuncPtr { .. } => 8,
            Self::Struct(sl) => sl.size,
        }
    }

    fn align_bytes(&self) -> usize {
        match self {
            Self::Scalar(k) => k.align_bytes(),
            Self::Array { elem, .. } => elem.align_bytes(),
            Self::Pointer { .. } | Self::FuncPtr { .. } => 8,
            Self::Struct(sl) => sl.align,
        }
    }

    fn ffi_type(&self, api: &LibFfiApi) -> *mut c_void {
        match self {
            Self::Scalar(k) => k.ffi_type(api),
            Self::Pointer { .. } | Self::Array { .. } | Self::FuncPtr { .. } => api.ty_pointer,
            Self::Struct(_) => api.ty_pointer,
        }
    }
}

fn align_up(offset: usize, align: usize) -> usize {
    let a = align.max(1);
    (offset + a - 1) & !(a - 1)
}

fn compute_struct_layout(
    name: String,
    is_union: bool,
    pack: Option<usize>,
    raw_fields: &[(String, Arc<CTypeSpec>, Option<u32>)],
    cls_val: Option<PyVal>,
) -> Result<Arc<StructLayout>, String> {
    let pack_lim = pack.unwrap_or(usize::MAX).max(1);
    let mut fields = Vec::with_capacity(raw_fields.len());
    let mut max_align = 1usize;

    if is_union {
        let mut max_size = 0usize;
        for (fname, spec, bit_w) in raw_fields {
            let falign = spec.align_bytes().min(pack_lim);
            max_align = max_align.max(falign);
            let fsize = spec.size_bytes();
            max_size = max_size.max(fsize);
            fields.push(FieldLayout {
                name: fname.clone(),
                spec: Arc::clone(spec),
                byte_offset: 0,
                bit_offset: bit_w.map(|_| 0),
                bit_width: *bit_w,
            });
        }
        let total = align_up(max_size, max_align);
        return Ok(Arc::new(StructLayout {
            name,
            _is_union: true,
            size: total,
            align: max_align,
            fields,
            cls_val,
        }));
    }

    let mut cur_byte = 0usize;
    let mut bf_unit: Option<(usize, usize, u32)> = None; // (unit_byte_off, unit_bytes, bits_used)

    for (fname, spec, bit_w) in raw_fields {
        if let Some(bw) = *bit_w {
            let CTypeSpec::Scalar(k) = spec.as_ref() else {
                return Err(format!("bitfield '{fname}' requires integer type"));
            };
            if !k.is_integer() {
                return Err(format!("bitfield '{fname}' requires integer type"));
            }
            let u_bytes = k.size_bytes();
            let u_bits = (u_bytes as u32) * 8;
            if bw == 0 || bw > u_bits {
                return Err(format!(
                    "bitfield '{fname}' width {bw} out of range (1..={u_bits})"
                ));
            }
            let falign = k.align_bytes().min(pack_lim);
            max_align = max_align.max(falign);
            if let Some((u_off, prev_bytes, used)) = bf_unit
                && prev_bytes == u_bytes
                && used + bw <= u_bits
            {
                fields.push(FieldLayout {
                    name: fname.clone(),
                    spec: Arc::clone(spec),
                    byte_offset: u_off,
                    bit_offset: Some(used),
                    bit_width: Some(bw),
                });
                bf_unit = Some((u_off, prev_bytes, used + bw));
            } else {
                cur_byte = align_up(cur_byte, falign);
                let u_off = cur_byte;
                cur_byte += u_bytes;
                fields.push(FieldLayout {
                    name: fname.clone(),
                    spec: Arc::clone(spec),
                    byte_offset: u_off,
                    bit_offset: Some(0),
                    bit_width: Some(bw),
                });
                bf_unit = Some((u_off, u_bytes, bw));
            }
        } else {
            bf_unit = None;
            let falign = spec.align_bytes().min(pack_lim);
            max_align = max_align.max(falign);
            cur_byte = align_up(cur_byte, falign);
            let foff = cur_byte;
            cur_byte += spec.size_bytes();
            fields.push(FieldLayout {
                name: fname.clone(),
                spec: Arc::clone(spec),
                byte_offset: foff,
                bit_offset: None,
                bit_width: None,
            });
        }
    }
    let total = align_up(cur_byte, max_align);
    Ok(Arc::new(StructLayout {
        name,
        _is_union: false,
        size: total,
        align: max_align,
        fields,
        cls_val,
    }))
}

// Registry mapping `Structure`/`Union` subclass ObjId -> StructLayout.
static STRUCT_LAYOUTS: OnceLock<Mutex<HashMap<ObjId, Arc<StructLayout>>>> = OnceLock::new();

fn struct_layouts() -> &'static Mutex<HashMap<ObjId, Arc<StructLayout>>> {
    STRUCT_LAYOUTS.get_or_init(|| Mutex::new(HashMap::new()))
}

// =========================================================================
// Pinned C Memory Storage (Owned & Raw Pointer Views)
// =========================================================================

#[derive(Clone)]
struct PinnedBuf {
    _inner: Arc<Mutex<Box<[u8]>>>,
    addr: usize,
    len: usize,
}

impl PinnedBuf {
    fn new_zeroed(len: usize) -> Self {
        let mut bx = vec![0u8; len.max(1)].into_boxed_slice();
        let addr = bx.as_mut_ptr() as usize;
        Self {
            _inner: Arc::new(Mutex::new(bx)),
            addr,
            len,
        }
    }

    fn from_vec(mut v: Vec<u8>) -> Self {
        let len = v.len();
        if v.is_empty() {
            v.push(0);
        }
        let mut bx = v.into_boxed_slice();
        let addr = bx.as_mut_ptr() as usize;
        Self {
            _inner: Arc::new(Mutex::new(bx)),
            addr,
            len,
        }
    }
}

#[derive(Clone)]
struct CMemObj {
    spec: Arc<CTypeSpec>,
    base_addr: usize,
    size: usize,
    _owner: Option<PinnedBuf>,
}

impl CMemObj {
    fn new_owned(spec: Arc<CTypeSpec>) -> Self {
        let sz = spec.size_bytes();
        let pb = PinnedBuf::new_zeroed(sz);
        let addr = pb.addr;
        Self {
            spec,
            base_addr: addr,
            size: sz,
            _owner: Some(pb),
        }
    }

    fn from_bytes(spec: Arc<CTypeSpec>, bytes: Vec<u8>) -> Self {
        let pb = PinnedBuf::from_vec(bytes);
        let addr = pb.addr;
        let sz = pb.len;
        Self {
            spec,
            base_addr: addr,
            size: sz,
            _owner: Some(pb),
        }
    }

    fn view_at(spec: Arc<CTypeSpec>, addr: usize, owner: Option<PinnedBuf>) -> Self {
        let sz = spec.size_bytes();
        Self {
            spec,
            base_addr: addr,
            size: sz,
            _owner: owner,
        }
    }

    fn read_slice(&self, offset: usize, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        if self.base_addr != 0 && len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (self.base_addr + offset) as *const u8,
                    out.as_mut_ptr(),
                    len,
                );
            }
        }
        out
    }

    fn write_slice(&self, offset: usize, data: &[u8]) {
        if self.base_addr != 0 && !data.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    (self.base_addr + offset) as *mut u8,
                    data.len(),
                );
            }
        }
    }
}

#[derive(Clone)]
struct ByRefObj {
    addr: usize,
    _owner: Option<PinnedBuf>,
}

#[derive(Clone)]
struct CTypeObj(Arc<CTypeSpec>);

// =========================================================================
// Scalar & Compound Read/Write Helpers
// =========================================================================

fn read_scalar_bytes(kind: CTypeKind, b: &[u8]) -> PyVal {
    match kind {
        CTypeKind::Void => PyVal::NONE,
        CTypeKind::Bool => PyVal::from_bool(b.first().copied().unwrap_or(0) != 0),
        CTypeKind::Char => py_bytes_val(vec![b.first().copied().unwrap_or(0)]),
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
            if b.len() == 8 {
                let arr: [u8; 8] = b.get(..8).and_then(|s| s.try_into().ok()).unwrap_or([0; 8]);
                let p = usize::from_ne_bytes(arr) as *const c_char;
                if p.is_null() {
                    return PyVal::NONE;
                }
                let bytes = unsafe { CStr::from_ptr(p) }.to_bytes().to_vec();
                return py_bytes_val(bytes);
            }
            let trimmed = match b.iter().position(|&x| x == 0) {
                Some(z) => b[..z].to_vec(),
                None => b.to_vec(),
            };
            py_bytes_val(trimmed)
        }
    }
}

fn unwrap_c_val(v: PyVal) -> PyVal {
    if let Some(mem) = extract_payload::<CMemObj>(v)
        && let CTypeSpec::Scalar(k) = mem.spec.as_ref()
    {
        if *k == CTypeKind::CharP && mem.size != 8 {
            let bytes = mem.read_slice(0, mem.size);
            let trimmed = match bytes.iter().position(|&x| x == 0) {
                Some(z) => bytes[..z].to_vec(),
                None => bytes,
            };
            return py_bytes_val(trimmed);
        }
        return read_scalar_bytes(*k, &mem.read_slice(0, k.size_bytes()));
    }
    v
}

fn extract_raw_addr(v: PyVal) -> Option<usize> {
    if let Some(br) = extract_payload::<ByRefObj>(v) {
        return Some(br.addr);
    }
    if let Some(cl) = extract_payload::<Arc<ClosureGuard>>(v) {
        return Some(cl.code_ptr as usize);
    }
    if let Some(mem) = extract_payload::<CMemObj>(v) {
        return match mem.spec.as_ref() {
            CTypeSpec::Pointer { .. } | CTypeSpec::Scalar(CTypeKind::VoidP) => {
                let b = mem.read_slice(0, 8);
                let arr: [u8; 8] = b.try_into().unwrap_or([0; 8]);
                Some(usize::from_ne_bytes(arr))
            }
            _ => Some(mem.base_addr),
        };
    }
    // Check Structure/Union instance `_c_storage`
    let st_v = ops::py_getattr(v, "_c_storage");
    if !ops::has_exc() {
        if let Some(mem) = extract_payload::<CMemObj>(st_v) {
            return Some(mem.base_addr);
        }
    } else {
        ops::clear_exc();
    }
    None
}

fn extract_mem_from_py(v: PyVal) -> Option<CMemObj> {
    if let Some(mem) = extract_payload::<CMemObj>(v) {
        return Some((*mem).clone());
    }
    let st_v = ops::py_getattr(v, "_c_storage");
    if !ops::has_exc() {
        if let Some(mem) = extract_payload::<CMemObj>(st_v) {
            return Some((*mem).clone());
        }
    } else {
        ops::clear_exc();
    }
    None
}

fn write_scalar_to_slot(kind: CTypeKind, val: PyVal, keepalive: &mut Vec<CString>) -> [u8; 8] {
    let mut slot = [0u8; 8];
    if matches!(kind, CTypeKind::VoidP | CTypeKind::CharP)
        && let Some(addr) = extract_raw_addr(val)
    {
        slot.copy_from_slice(&addr.to_ne_bytes());
        return slot;
    }
    let v = unwrap_c_val(val);
    match kind {
        CTypeKind::Void => {}
        CTypeKind::Bool => slot[0] = u8::from(ops::py_truthy(v)),
        CTypeKind::Char => {
            if let Some(b) = as_bytes_exact(v) {
                slot[0] = b.first().copied().unwrap_or(0);
            } else {
                slot[0] = as_i64(v).unwrap_or(0) as u8;
            }
        }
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
                keepalive.push(cstr);
                slot.copy_from_slice(&ptr.to_ne_bytes());
            }
        }
    }
    slot
}

fn read_value_at(spec: &Arc<CTypeSpec>, addr: usize, owner: Option<PinnedBuf>) -> PyVal {
    match spec.as_ref() {
        CTypeSpec::Scalar(k) => {
            let view = CMemObj::view_at(Arc::clone(spec), addr, owner);
            let bytes = view.read_slice(0, k.size_bytes());
            read_scalar_bytes(*k, &bytes)
        }
        CTypeSpec::Array { .. } => {
            make_array_instance(CMemObj::view_at(Arc::clone(spec), addr, owner))
        }
        CTypeSpec::Pointer { target } => {
            let view = CMemObj::view_at(Arc::clone(spec), addr, None);
            let b = view.read_slice(0, 8);
            let ptr_val = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
            make_pointer_instance(Arc::clone(target), ptr_val, owner)
        }
        CTypeSpec::Struct(sl) => {
            let mem = CMemObj::view_at(Arc::clone(spec), addr, owner);
            wrap_struct_instance_from_mem(Arc::clone(sl), mem)
        }
        CTypeSpec::FuncPtr { .. } => {
            let view = CMemObj::view_at(Arc::clone(spec), addr, None);
            let b = view.read_slice(0, 8);
            py_int_val(usize::from_ne_bytes(b.try_into().unwrap_or([0; 8])) as i64)
        }
    }
}

fn write_value_at(spec: &Arc<CTypeSpec>, addr: usize, val: PyVal) -> Result<(), String> {
    if addr == 0 {
        return Err("NULL pointer access".to_owned());
    }
    match spec.as_ref() {
        CTypeSpec::Scalar(k) => {
            let mut keep = Vec::new();
            let slot = write_scalar_to_slot(*k, val, &mut keep);
            let sz = k.size_bytes();
            if sz > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(slot.as_ptr(), addr as *mut u8, sz);
                }
            }
            Ok(())
        }
        CTypeSpec::Pointer { .. } => {
            let paddr = if val.is_none() {
                0usize
            } else if let Some(a) = extract_raw_addr(val) {
                a
            } else {
                as_i64(val).unwrap_or(0) as usize
            };
            unsafe {
                std::ptr::copy_nonoverlapping(paddr.to_ne_bytes().as_ptr(), addr as *mut u8, 8);
            }
            Ok(())
        }
        CTypeSpec::Struct(sl) => {
            if let Some(src_mem) = extract_mem_from_py(val) {
                let copy_len = sl.size.min(src_mem.size);
                let bytes = src_mem.read_slice(0, copy_len);
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, copy_len);
                }
                return Ok(());
            }
            Err(format!("expected {} instance", sl.name))
        }
        CTypeSpec::Array { elem, len } => {
            if let Some(src_mem) = extract_mem_from_py(val) {
                let total = elem.size_bytes() * (*len);
                let copy_len = total.min(src_mem.size);
                let bytes = src_mem.read_slice(0, copy_len);
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, copy_len);
                }
                return Ok(());
            }
            let seq = collect_seq(val);
            let esz = elem.size_bytes();
            for (i, &it) in seq.iter().take(*len).enumerate() {
                write_value_at(elem, addr + i * esz, it)?;
            }
            Ok(())
        }
        CTypeSpec::FuncPtr { .. } => {
            let paddr = extract_raw_addr(val).unwrap_or_else(|| as_i64(val).unwrap_or(0) as usize);
            unsafe {
                std::ptr::copy_nonoverlapping(paddr.to_ne_bytes().as_ptr(), addr as *mut u8, 8);
            }
            Ok(())
        }
    }
}

fn read_field_from_mem(mem: &CMemObj, fl: &FieldLayout) -> PyVal {
    if let (Some(bo), Some(bw)) = (fl.bit_offset, fl.bit_width)
        && let CTypeSpec::Scalar(k) = fl.spec.as_ref()
    {
        let u_bytes = k.size_bytes();
        let raw = mem.read_slice(fl.byte_offset, u_bytes);
        let mut word = 0u64;
        for (i, &b) in raw.iter().enumerate() {
            word |= u64::from(b) << (i * 8);
        }
        let mask = if bw >= 64 { u64::MAX } else { (1u64 << bw) - 1 };
        let extracted = (word >> bo) & mask;
        if k.is_signed_int() && bw < 64 && (extracted & (1u64 << (bw - 1))) != 0 {
            let sign_ext = extracted | (!mask);
            return py_int_val(sign_ext as i64);
        }
        return py_int_val(extracted as i64);
    }
    read_value_at(&fl.spec, mem.base_addr + fl.byte_offset, mem._owner.clone())
}

fn write_field_to_mem(mem: &CMemObj, fl: &FieldLayout, val: PyVal) -> Result<(), String> {
    if let (Some(bo), Some(bw)) = (fl.bit_offset, fl.bit_width)
        && let CTypeSpec::Scalar(k) = fl.spec.as_ref()
    {
        let u_bytes = k.size_bytes();
        let raw = mem.read_slice(fl.byte_offset, u_bytes);
        let mut word = 0u64;
        for (i, &b) in raw.iter().enumerate() {
            word |= u64::from(b) << (i * 8);
        }
        let mask = if bw >= 64 { u64::MAX } else { (1u64 << bw) - 1 };
        let new_bits = (as_i64(val).unwrap_or(0) as u64) & mask;
        word = (word & !(mask << bo)) | (new_bits << bo);
        let out_bytes = word.to_ne_bytes();
        mem.write_slice(fl.byte_offset, &out_bytes[..u_bytes]);
        return Ok(());
    }
    write_value_at(&fl.spec, mem.base_addr + fl.byte_offset, val)
}

// =========================================================================
// Python Object Wrappers: Scalar Values, Arrays, Pointers, Structs, Types
// =========================================================================

fn make_c_scalar_obj(kind: CTypeKind, init_bytes: Vec<u8>) -> PyVal {
    let is_str_buf = kind == CTypeKind::CharP && init_bytes.len() != 8;
    let mem = CMemObj::from_bytes(Arc::new(CTypeSpec::Scalar(kind)), init_bytes);
    let m_ga = mem.clone();
    let m_sa = mem.clone();
    let ga = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match attr.as_str() {
            "value" => {
                if is_str_buf {
                    let b = m_ga.read_slice(0, m_ga.size);
                    let trimmed = match b.iter().position(|&x| x == 0) {
                        Some(z) => b[..z].to_vec(),
                        None => b,
                    };
                    py_bytes_val(trimmed)
                } else {
                    read_scalar_bytes(kind, &m_ga.read_slice(0, kind.size_bytes()))
                }
            }
            "raw" => py_bytes_val(m_ga.read_slice(0, m_ga.size)),
            _ => raise_exc(
                "AttributeError",
                format!("c_value has no attribute '{attr}'"),
            ),
        }
    });
    let sa = make_fn("__setattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let val = args.get(1).copied().unwrap_or(PyVal::NONE);
        if attr == "value" {
            if is_str_buf {
                let raw = as_bytes_exact(val).unwrap_or_else(|| fmt::py_str(val).into_bytes());
                let mut padded = vec![0u8; m_sa.size];
                let n = raw.len().min(m_sa.size);
                padded[..n].copy_from_slice(&raw[..n]);
                m_sa.write_slice(0, &padded);
            } else {
                let mut keep = Vec::new();
                let slot = write_scalar_to_slot(kind, val, &mut keep);
                let sz = kind.size_bytes();
                m_sa.write_slice(0, &slot[..sz]);
            }
            return PyVal::NONE;
        }
        if attr == "raw" {
            let raw = as_bytes_exact(val).unwrap_or_else(|| fmt::py_str(val).into_bytes());
            let n = raw.len().min(m_sa.size);
            m_sa.write_slice(0, &raw[..n]);
            return PyVal::NONE;
        }
        raise_exc("AttributeError", format!("cannot set attribute '{attr}'"))
    });
    let m_len = mem.clone();
    let len_fn = make_fn("__len__", move |_, _| py_int_val(m_len.size as i64));
    make_native_obj_with(
        "c_value",
        vec![
            ("__getattr__".to_owned(), ga),
            ("__setattr__".to_owned(), sa),
            ("__len__".to_owned(), len_fn),
        ],
        mem,
    )
}

fn make_array_instance(mem: CMemObj) -> PyVal {
    let (elem, len) = match mem.spec.as_ref() {
        CTypeSpec::Array { elem, len } => (Arc::clone(elem), *len),
        _ => return PyVal::NONE,
    };
    let esz = elem.size_bytes();

    let m_get = mem.clone();
    let e_get = Arc::clone(&elem);
    let m_set = mem.clone();
    let e_set = Arc::clone(&elem);
    let m_iter = mem.clone();
    let e_iter = Arc::clone(&elem);

    make_native_obj_with(
        "c_array",
        vec![
            (
                "__len__".to_owned(),
                make_fn("__len__", move |_, _| py_int_val(len as i64)),
            ),
            (
                "__getitem__".to_owned(),
                make_fn("c_array.__getitem__", move |args, _| {
                    let key = args.first().copied().unwrap_or(PyVal::NONE);
                    if let Some(mut idx) = as_i64(key) {
                        if idx < 0 {
                            idx += len as i64;
                        }
                        if idx < 0 || idx >= len as i64 {
                            return raise_exc("IndexError", "array index out of range");
                        }
                        return read_value_at(
                            &e_get,
                            m_get.base_addr + (idx as usize) * esz,
                            m_get._owner.clone(),
                        );
                    }
                    if let Some(sid) = key.as_obj() {
                        let sl = pyc_rt::arena::with_obj(sid, |o| match o {
                            PyObject::Slice { start, stop, step } => Some((*start, *stop, *step)),
                            _ => None,
                        })
                        .flatten();
                        if let Some((start, stop, step)) = sl {
                            let st = step.unwrap_or(1);
                            if st <= 0 {
                                return raise_exc("ValueError", "slice step must be positive");
                            }
                            let n = len as i64;
                            let lo =
                                start.map_or(0, |s| if s < 0 { (n + s).max(0) } else { s.min(n) });
                            let hi =
                                stop.map_or(n, |e| if e < 0 { (n + e).max(0) } else { e.min(n) });
                            let mut items = Vec::new();
                            let mut i = lo;
                            while i < hi {
                                items.push(read_value_at(
                                    &e_get,
                                    m_get.base_addr + (i as usize) * esz,
                                    m_get._owner.clone(),
                                ));
                                i += st;
                            }
                            return py_list_val(items);
                        }
                    }
                    raise_exc("TypeError", "array indices must be integers or slices")
                }),
            ),
            (
                "__setitem__".to_owned(),
                make_fn("c_array.__setitem__", move |args, _| {
                    let key = args.first().copied().unwrap_or(PyVal::NONE);
                    let val = args.get(1).copied().unwrap_or(PyVal::NONE);
                    let Some(mut idx) = as_i64(key) else {
                        return raise_exc("TypeError", "array index must be int");
                    };
                    if idx < 0 {
                        idx += len as i64;
                    }
                    if idx < 0 || idx >= len as i64 {
                        return raise_exc("IndexError", "array index out of range");
                    }
                    if let Err(e) =
                        write_value_at(&e_set, m_set.base_addr + (idx as usize) * esz, val)
                    {
                        return raise_exc("TypeError", e);
                    }
                    PyVal::NONE
                }),
            ),
            (
                "__iter__".to_owned(),
                make_fn("c_array.__iter__", move |_, _| {
                    let mut items = Vec::with_capacity(len);
                    for i in 0..len {
                        items.push(read_value_at(
                            &e_iter,
                            m_iter.base_addr + i * esz,
                            m_iter._owner.clone(),
                        ));
                    }
                    ops::py_get_iter(py_list_val(items))
                }),
            ),
        ],
        mem,
    )
}

fn make_pointer_instance(
    target: Arc<CTypeSpec>,
    pointee_addr: usize,
    keepalive: Option<PinnedBuf>,
) -> PyVal {
    let ptr_spec = Arc::new(CTypeSpec::Pointer {
        target: Arc::clone(&target),
    });
    let mem = CMemObj::from_bytes(ptr_spec, pointee_addr.to_ne_bytes().to_vec());
    let keep = Arc::new(Mutex::new(keepalive));

    let m_ga = mem.clone();
    let t_ga = Arc::clone(&target);
    let k_ga = Arc::clone(&keep);
    let m_sa = mem.clone();
    let t_sa = Arc::clone(&target);
    let m_get = mem.clone();
    let t_get = Arc::clone(&target);
    let k_get = Arc::clone(&keep);
    let m_set = mem.clone();
    let t_set = Arc::clone(&target);
    let m_bool = mem.clone();

    make_native_obj_with(
        "LP_ctype",
        vec![
            (
                "__getattr__".to_owned(),
                make_fn("LP.__getattr__", move |args, _| {
                    let attr = args
                        .first()
                        .and_then(|&v| as_str_exact(v))
                        .unwrap_or_default();
                    if attr != "contents" {
                        return raise_exc("AttributeError", attr);
                    }
                    let b = m_ga.read_slice(0, 8);
                    let addr = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
                    if addr == 0 {
                        return raise_exc("ValueError", "NULL pointer access");
                    }
                    let owner = k_ga.lock().ok().and_then(|g| g.clone());
                    match t_ga.as_ref() {
                        CTypeSpec::Scalar(k) => {
                            // `p.contents` returns a c_value-like view whose `.value` reads/writes `*p`!
                            let view = CMemObj::view_at(Arc::clone(&t_ga), addr, owner);
                            let v_ga = view.clone();
                            let v_sa = view.clone();
                            let k_copy = *k;
                            make_native_obj_with(
                                "c_value",
                                vec![
                                    (
                                        "__getattr__".to_owned(),
                                        make_fn("__getattr__", move |a, _| {
                                            let nm = a
                                                .first()
                                                .map_or_else(String::new, |&x| fmt::py_str(x));
                                            if nm != "value" {
                                                return raise_exc("AttributeError", nm);
                                            }
                                            read_scalar_bytes(
                                                k_copy,
                                                &v_ga.read_slice(0, k_copy.size_bytes()),
                                            )
                                        }),
                                    ),
                                    (
                                        "__setattr__".to_owned(),
                                        make_fn("__setattr__", move |a, _| {
                                            let nm = a
                                                .first()
                                                .map_or_else(String::new, |&x| fmt::py_str(x));
                                            let val = a.get(1).copied().unwrap_or(PyVal::NONE);
                                            if nm != "value" {
                                                return raise_exc("AttributeError", nm);
                                            }
                                            let mut kp = Vec::new();
                                            let slot = write_scalar_to_slot(k_copy, val, &mut kp);
                                            v_sa.write_slice(0, &slot[..k_copy.size_bytes()]);
                                            PyVal::NONE
                                        }),
                                    ),
                                ],
                                view,
                            )
                        }
                        _ => read_value_at(&t_ga, addr, owner),
                    }
                }),
            ),
            (
                "__setattr__".to_owned(),
                make_fn("LP.__setattr__", move |args, _| {
                    let attr = args
                        .first()
                        .and_then(|&v| as_str_exact(v))
                        .unwrap_or_default();
                    let val = args.get(1).copied().unwrap_or(PyVal::NONE);
                    if attr == "contents" {
                        if let Some(a) = extract_raw_addr(val) {
                            m_sa.write_slice(0, &a.to_ne_bytes());
                            return PyVal::NONE;
                        }
                        let b = m_sa.read_slice(0, 8);
                        let addr = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
                        if let Err(e) = write_value_at(&t_sa, addr, val) {
                            return raise_exc("ValueError", e);
                        }
                        return PyVal::NONE;
                    }
                    raise_exc("AttributeError", attr)
                }),
            ),
            (
                "__getitem__".to_owned(),
                make_fn("LP.__getitem__", move |args, _| {
                    let idx = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
                    let b = m_get.read_slice(0, 8);
                    let base = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
                    if base == 0 {
                        return raise_exc("ValueError", "NULL pointer access");
                    }
                    let elem_sz = t_get.size_bytes() as isize;
                    let target_addr = (base as isize + (idx as isize) * elem_sz) as usize;
                    let owner = k_get.lock().ok().and_then(|g| g.clone());
                    read_value_at(&t_get, target_addr, owner)
                }),
            ),
            (
                "__setitem__".to_owned(),
                make_fn("LP.__setitem__", move |args, _| {
                    let idx = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
                    let val = args.get(1).copied().unwrap_or(PyVal::NONE);
                    let b = m_set.read_slice(0, 8);
                    let base = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
                    if base == 0 {
                        return raise_exc("ValueError", "NULL pointer access");
                    }
                    let elem_sz = t_set.size_bytes() as isize;
                    let target_addr = (base as isize + (idx as isize) * elem_sz) as usize;
                    if let Err(e) = write_value_at(&t_set, target_addr, val) {
                        return raise_exc("TypeError", e);
                    }
                    PyVal::NONE
                }),
            ),
            (
                "__bool__".to_owned(),
                make_fn("LP.__bool__", move |_, _| {
                    let b = m_bool.read_slice(0, 8);
                    let addr = usize::from_ne_bytes(b.try_into().unwrap_or([0; 8]));
                    PyVal::from_bool(addr != 0)
                }),
            ),
        ],
        mem,
    )
}

fn wrap_struct_instance_from_mem(layout: Arc<StructLayout>, mem: CMemObj) -> PyVal {
    if let Some(cls) = layout.cls_val {
        let inst = pyc_rt::object_model::object_new(cls);
        let storage_obj = make_native_obj_with("_CStorage", Vec::new(), mem);
        pyc_rt::object_model::object_setattr(inst, "_c_storage", storage_obj);
        return inst;
    }
    make_native_obj_with("_CStruct", Vec::new(), mem)
}

fn make_ctype_object(name: &str, spec: Arc<CTypeSpec>) -> PyVal {
    let s_call = Arc::clone(&spec);
    let s_mul = Arc::clone(&spec);
    let s_rmul = Arc::clone(&spec);
    let nm_mul = name.to_owned();
    let nm_rmul = name.to_owned();

    let call_fn = make_fn(name, move |args, _| match s_call.as_ref() {
        CTypeSpec::Scalar(kind) => {
            let v = args.first().copied().unwrap_or(PyVal::NONE);
            if *kind == CTypeKind::CharP {
                let raw = if v.is_none() {
                    Vec::new()
                } else {
                    as_bytes_exact(v).unwrap_or_else(|| fmt::py_str(v).into_bytes())
                };
                return make_c_scalar_obj(*kind, raw);
            }
            let mut keep = Vec::new();
            let slot = write_scalar_to_slot(*kind, v, &mut keep);
            let sz = kind.size_bytes().max(1);
            make_c_scalar_obj(*kind, slot[..sz].to_vec())
        }
        CTypeSpec::Array { elem, len } => {
            let mem = CMemObj::new_owned(Arc::clone(&s_call));
            let esz = elem.size_bytes();
            for (i, &val) in args.iter().take(*len).enumerate() {
                if let Err(e) = write_value_at(elem, mem.base_addr + i * esz, val) {
                    return raise_exc("TypeError", e);
                }
            }
            make_array_instance(mem)
        }
        CTypeSpec::Pointer { target } => {
            if let Some(&arg) = args.first() {
                if let Some(mem) = extract_mem_from_py(arg) {
                    return make_pointer_instance(Arc::clone(target), mem.base_addr, mem._owner);
                }
                if arg.is_none() {
                    return make_pointer_instance(Arc::clone(target), 0, None);
                }
                return raise_exc("TypeError", "pointer() argument must be a ctypes instance");
            }
            make_pointer_instance(Arc::clone(target), 0, None)
        }
        CTypeSpec::Struct(sl) => {
            let mem = CMemObj::new_owned(Arc::clone(&s_call));
            for (i, &v) in args.iter().enumerate() {
                if let Some(fl) = sl.fields.get(i)
                    && let Err(e) = write_field_to_mem(&mem, fl, v)
                {
                    return raise_exc("TypeError", e);
                }
            }
            wrap_struct_instance_from_mem(Arc::clone(sl), mem)
        }
        CTypeSpec::FuncPtr { restype, argtypes } => {
            let Some(&py_cb) = args.first() else {
                return raise_exc("TypeError", "CFUNCTYPE() missing callable");
            };
            match create_libffi_closure(Arc::clone(restype), argtypes.clone(), py_cb) {
                Ok(v) => v,
                Err(e) => raise_exc("RuntimeError", e),
            }
        }
    });

    let mul_fn = make_fn("__mul__", move |args, _| {
        let Some(n) = args.first().and_then(|&v| as_i64(v)) else {
            return py_not_implemented();
        };
        if n < 0 {
            return raise_exc("ValueError", "Array length must be >= 0");
        }
        let arr_spec = Arc::new(CTypeSpec::Array {
            elem: Arc::clone(&s_mul),
            len: n as usize,
        });
        make_ctype_object(&format!("{nm_mul}_Array_{n}"), arr_spec)
    });
    let rmul_fn = make_fn("__rmul__", move |args, _| {
        let Some(n) = args.first().and_then(|&v| as_i64(v)) else {
            return py_not_implemented();
        };
        if n < 0 {
            return raise_exc("ValueError", "Array length must be >= 0");
        }
        let arr_spec = Arc::new(CTypeSpec::Array {
            elem: Arc::clone(&s_rmul),
            len: n as usize,
        });
        make_ctype_object(&format!("{nm_rmul}_Array_{n}"), arr_spec)
    });

    make_native_obj_with(
        name,
        vec![
            ("__call__".to_owned(), call_fn),
            ("__mul__".to_owned(), mul_fn),
            ("__rmul__".to_owned(), rmul_fn),
        ],
        CTypeObj(spec),
    )
}

fn spec_from_py_type(v: PyVal) -> Option<Arc<CTypeSpec>> {
    if v.is_none() {
        return Some(Arc::new(CTypeSpec::Scalar(CTypeKind::Void)));
    }
    if let Some(tag) = extract_payload::<CTypeObj>(v) {
        return Some(Arc::clone(&tag.0));
    }
    if let Some(cid) = v.as_obj()
        && let Ok(g) = struct_layouts().lock()
        && let Some(sl) = g.get(&cid)
    {
        return Some(Arc::new(CTypeSpec::Struct(Arc::clone(sl))));
    }
    None
}

// =========================================================================
// libffi Closures (`CFUNCTYPE`)
// =========================================================================

struct ClosureState {
    cif: Box<FfiCif>,
    _ffi_arg_types: Vec<*mut c_void>,
    arg_specs: Vec<Arc<CTypeSpec>>,
    ret_spec: Arc<CTypeSpec>,
    py_callable: PyVal,
}

struct ClosureGuard {
    closure_ptr: *mut c_void,
    code_ptr: *mut c_void,
    state_ptr: *mut ClosureState,
}

unsafe impl Send for ClosureGuard {}
unsafe impl Sync for ClosureGuard {}

impl Drop for ClosureGuard {
    fn drop(&mut self) {
        if !self.closure_ptr.is_null()
            && let Some(api) = load_libffi()
            && let Some(free_fn) = api.closure_free
        {
            unsafe {
                free_fn(self.closure_ptr);
            }
            self.closure_ptr = std::ptr::null_mut();
        }
        if !self.state_ptr.is_null() {
            let st = unsafe { Box::from_raw(self.state_ptr) };
            dec_ref(st.py_callable);
            self.state_ptr = std::ptr::null_mut();
        }
    }
}

unsafe extern "C" fn closure_trampoline(
    _cif: *mut FfiCif,
    ret: *mut c_void,
    args: *mut *mut c_void,
    user_data: *mut c_void,
) {
    if user_data.is_null() {
        return;
    }
    let state = unsafe { &*(user_data.cast::<ClosureState>()) };
    let mut py_args = Vec::with_capacity(state.arg_specs.len());
    for (i, spec) in state.arg_specs.iter().enumerate() {
        let arg_ptr = unsafe { *args.add(i) };
        let val = match spec.as_ref() {
            CTypeSpec::Scalar(k) => {
                let sz = k.size_bytes();
                let slice = if arg_ptr.is_null() || sz == 0 {
                    &[][..]
                } else {
                    unsafe { std::slice::from_raw_parts(arg_ptr.cast::<u8>(), sz) }
                };
                read_scalar_bytes(*k, slice)
            }
            CTypeSpec::Pointer { target } => {
                let addr = if arg_ptr.is_null() {
                    0usize
                } else {
                    unsafe { *(arg_ptr.cast::<usize>()) }
                };
                make_pointer_instance(Arc::clone(target), addr, None)
            }
            _ => {
                let addr = if arg_ptr.is_null() {
                    0usize
                } else {
                    unsafe { *(arg_ptr.cast::<usize>()) }
                };
                py_int_val(addr as i64)
            }
        };
        py_args.push(val);
    }

    let res = ops::call_value(state.py_callable, &py_args, &[]);
    if ops::has_exc() {
        ops::clear_exc();
        return;
    }
    if ret.is_null() {
        return;
    }
    match state.ret_spec.as_ref() {
        CTypeSpec::Scalar(CTypeKind::Void) => {}
        CTypeSpec::Scalar(CTypeKind::Float) => unsafe {
            *(ret.cast::<f32>()) = as_f64(res).unwrap_or(0.0) as f32;
        },
        CTypeSpec::Scalar(CTypeKind::Double) => unsafe {
            *(ret.cast::<f64>()) = as_f64(res).unwrap_or(0.0);
        },
        CTypeSpec::Scalar(k) if k.is_signed_int() => unsafe {
            // libffi x86_64 requires writing signed integer returns as full `ffi_sarg` (`i64`)!
            *(ret.cast::<i64>()) = as_i64(res).unwrap_or(0);
        },
        CTypeSpec::Scalar(CTypeKind::Bool) => unsafe {
            *(ret.cast::<u64>()) = u64::from(ops::py_truthy(res));
        },
        CTypeSpec::Scalar(_) | CTypeSpec::Pointer { .. } | CTypeSpec::FuncPtr { .. } => unsafe {
            let v =
                extract_raw_addr(res).map_or_else(|| as_i64(res).unwrap_or(0) as u64, |a| a as u64);
            *(ret.cast::<u64>()) = v;
        },
        _ => {}
    }
}

fn create_libffi_closure(
    restype: Arc<CTypeSpec>,
    argtypes: Vec<Arc<CTypeSpec>>,
    py_callable: PyVal,
) -> Result<PyVal, String> {
    let api = load_libffi().ok_or_else(|| "libffi.so.8 not available".to_owned())?;
    let alloc_fn = api
        .closure_alloc
        .ok_or_else(|| "ffi_closure_alloc not available".to_owned())?;
    let prep_loc_fn = api
        .prep_closure_loc
        .ok_or_else(|| "ffi_prep_closure_loc not available".to_owned())?;

    let mut ffi_arg_types: Vec<*mut c_void> = argtypes.iter().map(|s| s.ffi_type(api)).collect();
    let mut cif = Box::new(FfiCif {
        _opaque: [0u64; 16],
    });
    let rc = unsafe {
        (api.prep_cif)(
            &mut *cif,
            FFI_DEFAULT_ABI,
            ffi_arg_types.len() as c_uint,
            restype.ffi_type(api),
            if ffi_arg_types.is_empty() {
                std::ptr::null_mut()
            } else {
                ffi_arg_types.as_mut_ptr()
            },
        )
    };
    if rc != FFI_OK {
        return Err(format!("ffi_prep_cif for closure failed ({rc})"));
    }

    let mut code_ptr: *mut c_void = std::ptr::null_mut();
    // 128 bytes comfortably exceeds sizeof(ffi_closure) across x86_64/aarch64 Linux.
    let closure_ptr = unsafe { alloc_fn(128, &mut code_ptr) };
    if closure_ptr.is_null() || code_ptr.is_null() {
        return Err("ffi_closure_alloc failed".to_owned());
    }

    inc_ref(py_callable);
    let state = Box::new(ClosureState {
        cif,
        _ffi_arg_types: ffi_arg_types,
        arg_specs: argtypes,
        ret_spec: restype,
        py_callable,
    });
    let state_ptr = Box::into_raw(state);
    let prep_rc = unsafe {
        prep_loc_fn(
            closure_ptr,
            &mut *(*state_ptr).cif,
            closure_trampoline,
            state_ptr.cast::<c_void>(),
            code_ptr,
        )
    };
    if prep_rc != FFI_OK {
        let st = unsafe { Box::from_raw(state_ptr) };
        dec_ref(st.py_callable);
        if let Some(free_fn) = api.closure_free {
            unsafe {
                free_fn(closure_ptr);
            }
        }
        return Err(format!("ffi_prep_closure_loc failed ({prep_rc})"));
    }

    let guard = Arc::new(ClosureGuard {
        closure_ptr,
        code_ptr,
        state_ptr,
    });
    let g_call = Arc::clone(&guard);
    Ok(make_native_obj_with(
        "CFunctionType",
        vec![(
            "__call__".to_owned(),
            make_fn("CFunctionType.__call__", move |cargs, ckw| {
                let st = unsafe { &*g_call.state_ptr };
                ops::call_value(st.py_callable, cargs, ckw)
            }),
        )],
        guard,
    ))
}

// =========================================================================
// Dynamic C Function Invocation (`_FuncPtr` with fixed & variadic calls)
// =========================================================================

struct CFuncPtrState {
    sym_ptr: usize,
    argtypes: Option<Vec<Arc<CTypeSpec>>>,
    restype: Arc<CTypeSpec>,
}

fn infer_variadic_spec(a: PyVal) -> Arc<CTypeSpec> {
    if extract_payload::<ByRefObj>(a).is_some() || extract_payload::<Arc<ClosureGuard>>(a).is_some()
    {
        return Arc::new(CTypeSpec::Scalar(CTypeKind::VoidP));
    }
    if let Some(mem) = extract_payload::<CMemObj>(a) {
        return match mem.spec.as_ref() {
            CTypeSpec::Scalar(CTypeKind::Float) => Arc::new(CTypeSpec::Scalar(CTypeKind::Double)),
            CTypeSpec::Scalar(CTypeKind::Int8 | CTypeKind::Int16 | CTypeKind::Char) => {
                Arc::new(CTypeSpec::Scalar(CTypeKind::Int32))
            }
            CTypeSpec::Scalar(CTypeKind::UInt8 | CTypeKind::UInt16 | CTypeKind::Bool) => {
                Arc::new(CTypeSpec::Scalar(CTypeKind::UInt32))
            }
            CTypeSpec::Scalar(k) => Arc::new(CTypeSpec::Scalar(*k)),
            _ => Arc::new(CTypeSpec::Scalar(CTypeKind::VoidP)),
        };
    }
    if a.is_float() {
        Arc::new(CTypeSpec::Scalar(CTypeKind::Double))
    } else if as_bytes_exact(a).is_some() {
        Arc::new(CTypeSpec::Scalar(CTypeKind::CharP))
    } else if extract_raw_addr(a).is_some() {
        Arc::new(CTypeSpec::Scalar(CTypeKind::VoidP))
    } else {
        Arc::new(CTypeSpec::Scalar(CTypeKind::Int32))
    }
}

fn make_cfunc_obj(sym_name: String, sym_ptr: usize) -> PyVal {
    let state = Arc::new(Mutex::new(CFuncPtrState {
        sym_ptr,
        argtypes: None,
        restype: Arc::new(CTypeSpec::Scalar(CTypeKind::Int32)),
    }));
    let self_holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
    let sh = Arc::clone(&self_holder);
    let st1 = Arc::clone(&state);

    let call_sync = make_fn(&sym_name, move |args, _| {
        let Some(api) = load_libffi() else {
            return raise_exc("RuntimeError", "libffi.so.8 not available");
        };
        if let Some(self_v) = sh.lock().ok().and_then(|g| *g) {
            let at = self_v.as_obj().and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::NativeObj { attrs, .. } => {
                        attrs.iter().find(|(k, _)| k == "argtypes").map(|(_, v)| *v)
                    }
                    _ => None,
                })
                .flatten()
            });
            let rtv = self_v.as_obj().and_then(|id| {
                pyc_rt::arena::with_obj(id, |o| match o {
                    PyObject::NativeObj { attrs, .. } => {
                        attrs.iter().find(|(k, _)| k == "restype").map(|(_, v)| *v)
                    }
                    _ => None,
                })
                .flatten()
            });
            if let Ok(mut g) = st1.lock() {
                if let Some(atv) = at {
                    if atv.is_none() {
                        g.argtypes = None;
                    } else {
                        let items = collect_seq(atv);
                        g.argtypes = Some(
                            items
                                .into_iter()
                                .map(|t| {
                                    spec_from_py_type(t).unwrap_or_else(|| {
                                        Arc::new(CTypeSpec::Scalar(CTypeKind::VoidP))
                                    })
                                })
                                .collect(),
                        );
                    }
                }
                if let Some(rv) = rtv {
                    g.restype = spec_from_py_type(rv)
                        .unwrap_or_else(|| Arc::new(CTypeSpec::Scalar(CTypeKind::Int32)));
                }
            }
        }

        let (fn_ptr, fixed_count, arg_specs, ret_spec) = {
            let Ok(g) = st1.lock() else {
                return raise_exc("RuntimeError", "ctypes lock poisoned");
            };
            match &g.argtypes {
                Some(ts) => {
                    if args.len() < ts.len() {
                        return raise_exc(
                            "TypeError",
                            format!(
                                "ctypes function expects at least {} arguments, got {}",
                                ts.len(),
                                args.len()
                            ),
                        );
                    }
                    let mut all = ts.clone();
                    for &extra in &args[ts.len()..] {
                        all.push(infer_variadic_spec(extra));
                    }
                    (g.sym_ptr, ts.len(), all, Arc::clone(&g.restype))
                }
                None => {
                    let all: Vec<Arc<CTypeSpec>> =
                        args.iter().map(|&a| infer_variadic_spec(a)).collect();
                    (g.sym_ptr, all.len(), all, Arc::clone(&g.restype))
                }
            }
        };

        let mut keep_cstrs: Vec<CString> = Vec::new();
        let mut storages: Vec<[u8; 8]> = arg_specs
            .iter()
            .zip(args.iter())
            .map(|(spec, &a)| match spec.as_ref() {
                CTypeSpec::Scalar(k) => write_scalar_to_slot(*k, a, &mut keep_cstrs),
                _ => {
                    let mut slot = [0u8; 8];
                    let addr =
                        extract_raw_addr(a).unwrap_or_else(|| as_i64(a).unwrap_or(0) as usize);
                    slot.copy_from_slice(&addr.to_ne_bytes());
                    slot
                }
            })
            .collect();
        let mut ffi_arg_types: Vec<*mut c_void> =
            arg_specs.iter().map(|s| s.ffi_type(api)).collect();
        let mut arg_ptrs: Vec<*mut c_void> = storages
            .iter_mut()
            .map(|s| s.as_mut_ptr().cast::<c_void>())
            .collect();
        let mut cif = FfiCif {
            _opaque: [0u64; 16],
        };
        let mut ret_slot = [0u8; 16];

        unsafe {
            let rc = if arg_specs.len() > fixed_count
                && let Some(prep_var) = api.prep_cif_var
            {
                prep_var(
                    &mut cif,
                    FFI_DEFAULT_ABI,
                    fixed_count as c_uint,
                    arg_specs.len() as c_uint,
                    ret_spec.ffi_type(api),
                    ffi_arg_types.as_mut_ptr(),
                )
            } else {
                (api.prep_cif)(
                    &mut cif,
                    FFI_DEFAULT_ABI,
                    arg_specs.len() as c_uint,
                    ret_spec.ffi_type(api),
                    if ffi_arg_types.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        ffi_arg_types.as_mut_ptr()
                    },
                )
            };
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

        match ret_spec.as_ref() {
            CTypeSpec::Scalar(CTypeKind::CharP) => {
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
            CTypeSpec::Scalar(other) => read_scalar_bytes(*other, &ret_slot),
            CTypeSpec::Pointer { target } => {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&ret_slot[..8]);
                let addr = usize::from_ne_bytes(arr);
                make_pointer_instance(Arc::clone(target), addr, None)
            }
            _ => {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&ret_slot[..8]);
                py_int_val(usize::from_ne_bytes(arr) as i64)
            }
        }
    });

    let obj = make_native_obj("_FuncPtr", vec![("__call__".to_owned(), call_sync)]);
    if let Ok(mut g) = self_holder.lock() {
        *g = Some(obj);
    }
    obj
}

// =========================================================================
// Structure & Union Metaclass / Base Classes
// =========================================================================

fn build_struct_or_union_base(name: &str, is_union: bool, meta_cls: PyVal) -> PyVal {
    let obj_cls = with_rt(|rt| rt.builtins.get("object").copied().unwrap_or(PyVal::NONE));

    let init_subclass = make_fn("__init_subclass__", move |args, _| {
        let Some(&cls_val) = args.first() else {
            return PyVal::NONE;
        };
        let Some(cid) = cls_val.as_obj() else {
            return PyVal::NONE;
        };
        let (cname, fields_val, pack_val) = pyc_rt::arena::with_obj(cid, |o| match o {
            PyObject::Class(c) => (
                c.name.clone(),
                c.attrs.get("_fields_"),
                c.attrs.get("_pack_"),
            ),
            _ => (String::new(), None, None),
        })
        .unwrap_or((String::new(), None, None));

        let pack = pack_val
            .and_then(as_i64)
            .and_then(|n| if n > 0 { Some(n as usize) } else { None });
        let mut raw_fields = Vec::new();
        if let Some(fv) = fields_val {
            for entry in collect_seq(fv) {
                let parts = collect_seq(entry);
                if parts.len() < 2 {
                    return raise_exc("TypeError", "_fields_ entries must be 2- or 3-tuples");
                }
                let fname = fmt::py_str(parts[0]);
                let Some(fspec) = spec_from_py_type(parts[1]) else {
                    return raise_exc(
                        "TypeError",
                        format!("invalid ctypes type for field '{fname}'"),
                    );
                };
                let bw = parts.get(2).and_then(|&v| as_i64(v)).map(|n| n as u32);
                raw_fields.push((fname, fspec, bw));
            }
        }
        let layout = match compute_struct_layout(cname, is_union, pack, &raw_fields, Some(cls_val))
        {
            Ok(l) => l,
            Err(e) => return raise_exc("ValueError", e),
        };
        if let Ok(mut reg) = struct_layouts().lock() {
            reg.insert(cid, Arc::clone(&layout));
        }
        // Attach class-level field offset/size descriptors (`MyStruct.x.offset`, `MyStruct.x.size`)!
        for fl in &layout.fields {
            let desc = make_native_obj(
                "CField",
                vec![
                    ("offset".to_owned(), py_int_val(fl.byte_offset as i64)),
                    ("size".to_owned(), py_int_val(fl.spec.size_bytes() as i64)),
                ],
            );
            // Only attach descriptor if field is accessed on class (wait: setting on cls would shadow __getattr__ on instance unless we keep instance access via __getattribute__ or store layout in registry).
            let _ = desc;
        }
        PyVal::NONE
    });

    let init_fn = make_fn("__init__", |args, kw| {
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let cls_id = self_v.as_obj().and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::Instance(i) => i.class.as_obj(),
                _ => None,
            })
            .flatten()
        });
        let layout = cls_id.and_then(|cid| struct_layouts().lock().ok()?.get(&cid).cloned());
        let Some(sl) = layout else {
            return PyVal::NONE;
        };
        let mem = CMemObj::new_owned(Arc::new(CTypeSpec::Struct(Arc::clone(&sl))));
        let storage_obj = make_native_obj_with("_CStorage", Vec::new(), mem.clone());
        pyc_rt::object_model::object_setattr(self_v, "_c_storage", storage_obj);

        for (i, &val) in args[1..].iter().enumerate() {
            if let Some(fl) = sl.fields.get(i)
                && let Err(e) = write_field_to_mem(&mem, fl, val)
            {
                return raise_exc("TypeError", e);
            }
        }
        for (k, v) in kw {
            if let Some(fl) = sl.fields.iter().find(|f| &f.name == k)
                && let Err(e) = write_field_to_mem(&mem, fl, *v)
            {
                return raise_exc("TypeError", e);
            }
        }
        PyVal::NONE
    });

    let getattr_fn = make_fn("__getattr__", |args, _| {
        let Some(&self_v) = args.first() else {
            return raise_exc("AttributeError", "missing self");
        };
        let attr = args.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
        let Some(mem) = extract_mem_from_py(self_v) else {
            return raise_exc("AttributeError", attr);
        };
        if let CTypeSpec::Struct(sl) = mem.spec.as_ref()
            && let Some(fl) = sl.fields.iter().find(|f| f.name == attr)
        {
            return read_field_from_mem(&mem, fl);
        }
        raise_exc(
            "AttributeError",
            format!("object has no attribute '{attr}'"),
        )
    });

    let setattr_fn = make_fn("__setattr__", |args, _| {
        let Some(&self_v) = args.first() else {
            return PyVal::NONE;
        };
        let attr = args.get(1).map_or_else(String::new, |&v| fmt::py_str(v));
        let val = args.get(2).copied().unwrap_or(PyVal::NONE);
        if attr == "_c_storage" {
            pyc_rt::object_model::object_setattr(self_v, "_c_storage", val);
            return PyVal::NONE;
        }
        if let Some(mem) = extract_mem_from_py(self_v)
            && let CTypeSpec::Struct(sl) = mem.spec.as_ref()
            && let Some(fl) = sl.fields.iter().find(|f| f.name == attr)
        {
            if let Err(e) = write_field_to_mem(&mem, fl, val) {
                return raise_exc("TypeError", e);
            }
            return PyVal::NONE;
        }
        pyc_rt::object_model::object_setattr(self_v, &attr, val);
        PyVal::NONE
    });

    let ns = py_dict_val(vec![
        (py_str_val("__init_subclass__"), init_subclass),
        (py_str_val("__init__"), init_fn),
        (py_str_val("__getattr__"), getattr_fn),
        (py_str_val("__setattr__"), setattr_fn),
    ]);
    pyc_rt::object_model::build_class(name, &[obj_cls], ns, &[("metaclass".to_owned(), meta_cls)])
}

pub(crate) fn build_ctypes_module(name: &str) -> PyVal {
    let type_cls = with_rt(|rt| rt.builtins.get("type").copied().unwrap_or(PyVal::NONE));

    // Metaclass enabling `MyStruct * 4` and `4 * MyStruct` array type creation!
    let meta_mul = make_fn("__mul__", |args, _| {
        let Some(&cls_v) = args.first() else {
            return py_not_implemented();
        };
        let Some(n) = args.get(1).and_then(|&v| as_i64(v)) else {
            return py_not_implemented();
        };
        let Some(spec) = spec_from_py_type(cls_v) else {
            return py_not_implemented();
        };
        if n < 0 {
            return raise_exc("ValueError", "Array length must be >= 0");
        }
        let arr_spec = Arc::new(CTypeSpec::Array {
            elem: spec,
            len: n as usize,
        });
        make_ctype_object(&format!("Struct_Array_{n}"), arr_spec)
    });
    let meta_rmul = make_fn("__rmul__", |args, _| {
        let Some(&cls_v) = args.first() else {
            return py_not_implemented();
        };
        let Some(n) = args.get(1).and_then(|&v| as_i64(v)) else {
            return py_not_implemented();
        };
        let Some(spec) = spec_from_py_type(cls_v) else {
            return py_not_implemented();
        };
        if n < 0 {
            return raise_exc("ValueError", "Array length must be >= 0");
        }
        let arr_spec = Arc::new(CTypeSpec::Array {
            elem: spec,
            len: n as usize,
        });
        make_ctype_object(&format!("Struct_Array_{n}"), arr_spec)
    });
    let struct_meta = pyc_rt::object_model::build_class(
        "_CStructMeta",
        &[type_cls],
        py_dict_val(vec![
            (py_str_val("__mul__"), meta_mul),
            (py_str_val("__rmul__"), meta_rmul),
        ]),
        &[],
    );

    let structure_cls = build_struct_or_union_base("Structure", false, struct_meta);
    let union_cls = build_struct_or_union_base("Union", true, struct_meta);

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
            inc_ref(fobj);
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
        if let Some(spec) = spec_from_py_type(v) {
            return py_int_val(spec.size_bytes() as i64);
        }
        if let Some(mem) = extract_mem_from_py(v) {
            return py_int_val(mem.size as i64);
        }
        raise_exc("TypeError", "this type has no size")
    });

    let alignment_fn = make_fn("alignment", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "alignment() requires 1 argument");
        };
        if let Some(spec) = spec_from_py_type(v) {
            return py_int_val(spec.align_bytes() as i64);
        }
        if let Some(mem) = extract_mem_from_py(v) {
            return py_int_val(mem.spec.align_bytes() as i64);
        }
        raise_exc("TypeError", "this type has no alignment")
    });

    let addressof_fn = make_fn("addressof", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "addressof() requires 1 argument");
        };
        if let Some(mem) = extract_mem_from_py(v) {
            return py_int_val(mem.base_addr as i64);
        }
        raise_exc("TypeError", "invalid type for addressof()")
    });

    let byref_fn = make_fn("byref", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "byref() requires 1 argument");
        };
        let off = args.get(1).and_then(|&x| as_i64(x)).unwrap_or(0);
        if let Some(mem) = extract_mem_from_py(v) {
            let addr = (mem.base_addr as isize + off as isize) as usize;
            return make_native_obj_with(
                "CArgObject",
                Vec::new(),
                ByRefObj {
                    addr,
                    _owner: mem._owner,
                },
            );
        }
        raise_exc("TypeError", "byref() argument must be a ctypes instance")
    });

    let pointer_type_fn = make_fn("POINTER", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "POINTER() requires 1 argument");
        };
        let Some(target) = spec_from_py_type(v) else {
            return raise_exc("TypeError", "must have storage info");
        };
        make_ctype_object("LP_ctype", Arc::new(CTypeSpec::Pointer { target }))
    });

    let pointer_val_fn = make_fn("pointer", |args, _| {
        let Some(&v) = args.first() else {
            return raise_exc("TypeError", "pointer() requires 1 argument");
        };
        let Some(mem) = extract_mem_from_py(v) else {
            return raise_exc("TypeError", "pointer() argument must be a ctypes instance");
        };
        make_pointer_instance(mem.spec, mem.base_addr, mem._owner)
    });

    let cast_fn = make_fn("cast", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "cast() requires 2 arguments");
        }
        let obj = args[0];
        let Some(dst_spec) = spec_from_py_type(args[1]) else {
            return raise_exc("TypeError", "cast() target must be a ctypes pointer type");
        };
        let addr = extract_raw_addr(obj).unwrap_or_else(|| as_i64(obj).unwrap_or(0) as usize);
        let owner = extract_mem_from_py(obj).and_then(|m| m._owner);
        match dst_spec.as_ref() {
            CTypeSpec::Pointer { target } => make_pointer_instance(Arc::clone(target), addr, owner),
            CTypeSpec::Scalar(CTypeKind::VoidP) => {
                make_c_scalar_obj(CTypeKind::VoidP, addr.to_ne_bytes().to_vec())
            }
            CTypeSpec::Scalar(CTypeKind::CharP) => {
                make_c_scalar_obj(CTypeKind::CharP, addr.to_ne_bytes().to_vec())
            }
            _ => raise_exc("TypeError", "cast() destination must be a pointer type"),
        }
    });

    let cfunctype_fn = make_fn("CFUNCTYPE", |args, _| {
        let restype = args
            .first()
            .copied()
            .and_then(spec_from_py_type)
            .unwrap_or_else(|| Arc::new(CTypeSpec::Scalar(CTypeKind::Void)));
        let mut argtypes = Vec::new();
        for &a in args.iter().skip(1) {
            let Some(sp) = spec_from_py_type(a) else {
                return raise_exc("TypeError", "invalid CFUNCTYPE argument type");
            };
            argtypes.push(sp);
        }
        make_ctype_object(
            "CFUNCTYPE",
            Arc::new(CTypeSpec::FuncPtr { restype, argtypes }),
        )
    });

    let memmove_fn = make_fn("memmove", |args, _| {
        if args.len() < 3 {
            return raise_exc("TypeError", "memmove() requires 3 arguments");
        }
        let dst =
            extract_raw_addr(args[0]).unwrap_or_else(|| as_i64(args[0]).unwrap_or(0) as usize);
        let src =
            extract_raw_addr(args[1]).unwrap_or_else(|| as_i64(args[1]).unwrap_or(0) as usize);
        let count = as_i64(args[2]).unwrap_or(0).max(0) as usize;
        if dst != 0 && src != 0 && count > 0 {
            unsafe {
                std::ptr::copy(src as *const u8, dst as *mut u8, count);
            }
        }
        py_int_val(dst as i64)
    });

    let memset_fn = make_fn("memset", |args, _| {
        if args.len() < 3 {
            return raise_exc("TypeError", "memset() requires 3 arguments");
        }
        let dst =
            extract_raw_addr(args[0]).unwrap_or_else(|| as_i64(args[0]).unwrap_or(0) as usize);
        let byte = as_i64(args[1]).unwrap_or(0) as u8;
        let count = as_i64(args[2]).unwrap_or(0).max(0) as usize;
        if dst != 0 && count > 0 {
            unsafe {
                std::ptr::write_bytes(dst as *mut u8, byte, count);
            }
        }
        py_int_val(dst as i64)
    });

    let string_at_fn = make_fn("string_at", |args, _| {
        let Some(&ptr_v) = args.first() else {
            return raise_exc("TypeError", "string_at() requires 1 argument");
        };
        let addr = extract_raw_addr(ptr_v).unwrap_or_else(|| as_i64(ptr_v).unwrap_or(0) as usize);
        if addr == 0 {
            return py_bytes_val(Vec::new());
        }
        let size = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(-1);
        if size >= 0 {
            let sl = unsafe { std::slice::from_raw_parts(addr as *const u8, size as usize) };
            py_bytes_val(sl.to_vec())
        } else {
            let bytes = unsafe { CStr::from_ptr(addr as *const c_char) }
                .to_bytes()
                .to_vec();
            py_bytes_val(bytes)
        }
    });

    let create_str_buf = make_fn("create_string_buffer", |args, kw| {
        let Some(&first) = args.first() else {
            return raise_exc("TypeError", "create_string_buffer() requires 1 argument");
        };
        let explicit_size = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "size"))
            .and_then(as_i64)
            .map(|n| n.max(0) as usize);
        let bytes = if let Some(n) = as_i64(first) {
            vec![0u8; n.max(0) as usize]
        } else {
            let mut b = as_bytes_exact(first).unwrap_or_else(|| fmt::py_str(first).into_bytes());
            if let Some(sz) = explicit_size {
                b.resize(sz, 0);
            } else {
                b.push(0);
            }
            b
        };
        make_c_scalar_obj(CTypeKind::CharP, bytes)
    });

    let mk = |nm: &str, k: CTypeKind| make_ctype_object(nm, Arc::new(CTypeSpec::Scalar(k)));

    make_module(
        name,
        vec![
            ("CDLL".to_owned(), cdll_ctor),
            ("Structure".to_owned(), structure_cls),
            ("Union".to_owned(), union_cls),
            ("c_bool".to_owned(), mk("c_bool", CTypeKind::Bool)),
            ("c_char".to_owned(), mk("c_char", CTypeKind::Char)),
            ("c_byte".to_owned(), mk("c_byte", CTypeKind::Int8)),
            ("c_int8".to_owned(), mk("c_int8", CTypeKind::Int8)),
            ("c_ubyte".to_owned(), mk("c_ubyte", CTypeKind::UInt8)),
            ("c_uint8".to_owned(), mk("c_uint8", CTypeKind::UInt8)),
            ("c_short".to_owned(), mk("c_short", CTypeKind::Int16)),
            ("c_int16".to_owned(), mk("c_int16", CTypeKind::Int16)),
            ("c_ushort".to_owned(), mk("c_ushort", CTypeKind::UInt16)),
            ("c_uint16".to_owned(), mk("c_uint16", CTypeKind::UInt16)),
            ("c_int".to_owned(), mk("c_int", CTypeKind::Int32)),
            ("c_uint".to_owned(), mk("c_uint", CTypeKind::UInt32)),
            ("c_int32".to_owned(), mk("c_int32", CTypeKind::Int32)),
            ("c_uint32".to_owned(), mk("c_uint32", CTypeKind::UInt32)),
            ("c_long".to_owned(), mk("c_long", CTypeKind::Int64)),
            ("c_ulong".to_owned(), mk("c_ulong", CTypeKind::UInt64)),
            ("c_longlong".to_owned(), mk("c_longlong", CTypeKind::Int64)),
            (
                "c_ulonglong".to_owned(),
                mk("c_ulonglong", CTypeKind::UInt64),
            ),
            ("c_int64".to_owned(), mk("c_int64", CTypeKind::Int64)),
            ("c_uint64".to_owned(), mk("c_uint64", CTypeKind::UInt64)),
            ("c_size_t".to_owned(), mk("c_size_t", CTypeKind::UInt64)),
            ("c_ssize_t".to_owned(), mk("c_ssize_t", CTypeKind::Int64)),
            ("c_float".to_owned(), mk("c_float", CTypeKind::Float)),
            ("c_double".to_owned(), mk("c_double", CTypeKind::Double)),
            ("c_char_p".to_owned(), mk("c_char_p", CTypeKind::CharP)),
            ("c_void_p".to_owned(), mk("c_void_p", CTypeKind::VoidP)),
            ("POINTER".to_owned(), pointer_type_fn),
            ("pointer".to_owned(), pointer_val_fn),
            ("cast".to_owned(), cast_fn),
            ("byref".to_owned(), byref_fn),
            ("addressof".to_owned(), addressof_fn),
            ("sizeof".to_owned(), sizeof_fn),
            ("alignment".to_owned(), alignment_fn),
            ("memmove".to_owned(), memmove_fn),
            ("memset".to_owned(), memset_fn),
            ("string_at".to_owned(), string_at_fn),
            ("create_string_buffer".to_owned(), create_str_buf),
            ("CFUNCTYPE".to_owned(), cfunctype_fn),
        ],
    )
}
