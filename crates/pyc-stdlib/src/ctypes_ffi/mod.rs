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

mod api;
mod memory;
mod objects;

pub(crate) use api::build_ctypes_module;
#[allow(unused_imports)]
use api::*;
#[allow(unused_imports)]
use memory::*;
#[allow(unused_imports)]
use objects::*;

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
