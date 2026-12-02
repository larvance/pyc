//! Phase 39 — Zero-Copy DLPack (`__dlpack__` / `__dlpack_device__`) & N-D Strided Tensor Engine (`dlpack.rs`).
//!
//! Implements the official DLPack C ABI (`DLDevice`, `DLDataType`, `DLTensor`, `DLManagedTensor`)
//! for zero-copy tensor exchange between `pyc` buffers (`list`, `array.array`, `memoryview`,
//! `NdTensor`), clean-room `pyc-capi` extensions, and CPython C/C++ tensor libraries (NumPy,
//! PyTorch CPU, etc.). Also supplies the general N-D strided [`NdBufferView`] consumed by
//! [`crate::buffer_ops`] for fused arbitrary-rank tensor expressions (`a * 2.5 + b - c`).

#![allow(unsafe_code)]

mod tensor;

#[allow(unused_imports)]
use crate::heap::{NativePayload, PyObject, dec_ref, inc_ref};
#[allow(unused_imports)]
use crate::hooks::acquire_buffer_view_nocopy;
#[allow(unused_imports)]
use crate::list_storage::{ListStorage, PyList};
#[allow(unused_imports)]
use crate::ops::{self, call_value, clear_exc, has_exc};
#[allow(unused_imports)]
use crate::val::PyVal;
#[allow(unused_imports)]
use std::ffi::c_void;
#[allow(unused_imports)]
use std::sync::{Arc, Mutex, OnceLock};

pub use self::tensor::{
    advance_coords, alloc_empty_nd_tensor, broadcast_nd_shapes, broadcast_strides_for,
    export_pyval_dlpack, make_nd_tensor_obj, py_from_dlpack, py_make_tensor, py_to_dlpack,
};
#[allow(unused_imports)]
use self::tensor::{build_nd_tolist, eval_nd_binary_op, make_rt_fn, scalar_as_f64};

pub const K_DL_CPU: i32 = 1;
pub const K_DL_CUDA: i32 = 2;

// Official DLPack data type codes.
pub const K_DL_INT: u8 = 0;
pub const K_DL_UINT: u8 = 1;
pub const K_DL_FLOAT: u8 = 2;
pub const K_DL_BOOL: u8 = 6;

/// Official DLPack `DLDevice` struct (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

/// Official DLPack `DLDataType` struct (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

/// Official DLPack `DLTensor` struct (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

/// Official DLPack `DLManagedTensor` struct (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// Supported scalar element types for general N-D strided views and tensor fusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NdDtype {
    F64,
    F32,
    I64,
    I32,
    U8,
    I8,
    Bool,
}

impl NdDtype {
    pub fn itemsize(self) -> usize {
        match self {
            NdDtype::F64 | NdDtype::I64 => 8,
            NdDtype::F32 | NdDtype::I32 => 4,
            NdDtype::U8 | NdDtype::I8 | NdDtype::Bool => 1,
        }
    }

    pub fn dl_dtype(self) -> DLDataType {
        match self {
            NdDtype::F64 => DLDataType {
                code: K_DL_FLOAT,
                bits: 64,
                lanes: 1,
            },
            NdDtype::F32 => DLDataType {
                code: K_DL_FLOAT,
                bits: 32,
                lanes: 1,
            },
            NdDtype::I64 => DLDataType {
                code: K_DL_INT,
                bits: 64,
                lanes: 1,
            },
            NdDtype::I32 => DLDataType {
                code: K_DL_INT,
                bits: 32,
                lanes: 1,
            },
            NdDtype::U8 => DLDataType {
                code: K_DL_UINT,
                bits: 8,
                lanes: 1,
            },
            NdDtype::I8 => DLDataType {
                code: K_DL_INT,
                bits: 8,
                lanes: 1,
            },
            NdDtype::Bool => DLDataType {
                code: K_DL_BOOL,
                bits: 8,
                lanes: 1,
            },
        }
    }

    pub fn from_dl_dtype(dt: DLDataType) -> Option<Self> {
        if dt.lanes != 1 {
            return None;
        }
        match (dt.code, dt.bits) {
            (K_DL_FLOAT, 64) => Some(NdDtype::F64),
            (K_DL_FLOAT, 32) => Some(NdDtype::F32),
            (K_DL_INT, 64) => Some(NdDtype::I64),
            (K_DL_INT, 32) => Some(NdDtype::I32),
            (K_DL_UINT, 8) => Some(NdDtype::U8),
            (K_DL_INT, 8) => Some(NdDtype::I8),
            (K_DL_BOOL, 8) => Some(NdDtype::Bool),
            _ => None,
        }
    }

    pub fn from_format(fmt: &str, itemsize: usize) -> Option<Self> {
        let f = fmt.strip_prefix(['@', '=', '<']).unwrap_or(fmt);
        match f {
            "d" if itemsize == 8 => Some(NdDtype::F64),
            "f" if itemsize == 4 => Some(NdDtype::F32),
            "q" | "l" if itemsize == 8 => Some(NdDtype::I64),
            "i" if itemsize == 4 => Some(NdDtype::I32),
            "B" if itemsize == 1 => Some(NdDtype::U8),
            "b" if itemsize == 1 => Some(NdDtype::I8),
            "?" if itemsize == 1 => Some(NdDtype::Bool),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            NdDtype::F64 => "float64",
            NdDtype::F32 => "float32",
            NdDtype::I64 => "int64",
            NdDtype::I32 => "int32",
            NdDtype::U8 => "uint8",
            NdDtype::I8 => "int8",
            NdDtype::Bool => "bool",
        }
    }
}

/// RAII owner guard for a consumed `DLManagedTensor` pointer (invokes `deleter` on drop).
#[derive(Debug)]
pub struct DlPackManagedGuard {
    pub(super) raw: usize,
}

impl Drop for DlPackManagedGuard {
    fn drop(&mut self) {
        if self.raw != 0 {
            let ptr = self.raw as *mut DLManagedTensor;
            self.raw = 0;
            // SAFETY: `ptr` was transferred to us via the DLPack `"dltensor"` consumption contract.
            unsafe {
                if let Some(deleter) = (*ptr).deleter {
                    deleter(ptr);
                }
            }
        }
    }
}

/// General N-D strided zero-copy buffer view (`ndim >= 1`) supporting arbitrary strides and
/// optional DLPack / Python owner lifetime retention.
#[derive(Debug)]
pub struct NdBufferView {
    pub ptr: usize,
    pub dtype: NdDtype,
    pub shape: Vec<usize>,
    /// Strides in **elements** (may be positive, 0 for broadcast, or negative).
    pub strides_elems: Vec<isize>,
    pub readonly: bool,
    /// Optional RAII DLPack guard keeping external memory alive while this view exists.
    pub _dlpack_guard: Option<Arc<DlPackManagedGuard>>,
    /// Optional owned backing buffer (for standalone `NdTensor` instances).
    pub _owned_backing: Option<Arc<Mutex<Vec<u8>>>>,
}

impl NdBufferView {
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn total_elems(&self) -> usize {
        self.shape.iter().copied().product()
    }

    pub fn is_c_contiguous(&self) -> bool {
        let mut expected = 1isize;
        for (&dim, &st) in self.shape.iter().rev().zip(self.strides_elems.iter().rev()) {
            if dim > 1 && st != expected {
                return false;
            }
            expected = expected.saturating_mul(dim as isize);
        }
        true
    }

    /// Reads the element at signed element offset `elem_off` from `self.ptr` as `f64`.
    ///
    /// # Safety
    /// Caller must guarantee `elem_off` lies within the live allocation backing `self.ptr`.
    #[inline]
    pub unsafe fn read_f64(&self, elem_off: isize) -> f64 {
        unsafe {
            match self.dtype {
                NdDtype::F64 => *(self.ptr as *const f64).offset(elem_off),
                NdDtype::F32 => f64::from(*(self.ptr as *const f32).offset(elem_off)),
                NdDtype::I64 => *(self.ptr as *const i64).offset(elem_off) as f64,
                NdDtype::I32 => f64::from(*(self.ptr as *const i32).offset(elem_off)),
                NdDtype::U8 => f64::from(*(self.ptr as *const u8).offset(elem_off)),
                NdDtype::I8 => f64::from(*(self.ptr as *const i8).offset(elem_off)),
                NdDtype::Bool => {
                    if *(self.ptr as *const u8).offset(elem_off) != 0 {
                        1.0
                    } else {
                        0.0
                    }
                }
            }
        }
    }

    /// Writes `val` at signed element offset `elem_off` from `self.ptr`.
    ///
    /// # Safety
    /// Caller must guarantee `elem_off` lies within a writable live allocation backing `self.ptr`.
    #[inline]
    pub unsafe fn write_f64(&self, elem_off: isize, val: f64) {
        unsafe {
            match self.dtype {
                NdDtype::F64 => *(self.ptr as *mut f64).offset(elem_off) = val,
                NdDtype::F32 => *(self.ptr as *mut f32).offset(elem_off) = val as f32,
                NdDtype::I64 => *(self.ptr as *mut i64).offset(elem_off) = val as i64,
                NdDtype::I32 => *(self.ptr as *mut i32).offset(elem_off) = val as i32,
                NdDtype::U8 => *(self.ptr as *mut u8).offset(elem_off) = val as u8,
                NdDtype::I8 => *(self.ptr as *mut i8).offset(elem_off) = val as i8,
                NdDtype::Bool => {
                    *(self.ptr as *mut u8).offset(elem_off) = u8::from(val != 0.0);
                }
            }
        }
    }
}

/// Payload stored inside a `pyc` `"PyCapsule"` `NativeObj` representing a DLPack capsule.
#[derive(Debug)]
pub struct DlPackCapsulePayload {
    pub managed: Mutex<usize>,
    pub name: Mutex<String>,
}

impl Drop for DlPackCapsulePayload {
    fn drop(&mut self) {
        // Per the DLPack spec: if the capsule was NEVER consumed (still named `"dltensor"`),
        // the capsule destructor MUST invoke `DLManagedTensor::deleter` to prevent leaks!
        let still_unconsumed = self
            .name
            .lock()
            .ok()
            .is_some_and(|n| n.as_str() == "dltensor");
        let ptr_addr = self
            .managed
            .lock()
            .ok()
            .map(|mut g| {
                let p = *g;
                *g = 0;
                p
            })
            .unwrap_or(0);
        if still_unconsumed && ptr_addr != 0 {
            let ptr = ptr_addr as *mut DLManagedTensor;
            // SAFETY: unconsumed `DLManagedTensor` owned exclusively by this capsule.
            unsafe {
                if let Some(deleter) = (*ptr).deleter {
                    deleter(ptr);
                }
            }
        }
    }
}

/// Hook registered by `pyc-capi-bridge` so foreign CPython `PyCapsule`s (`"dltensor"`) can be
/// consumed zero-copy into `*mut DLManagedTensor` and renamed to `"used_dltensor"`.
type ForeignDlPackConsumeHook = fn(PyVal) -> Option<usize>;

static FOREIGN_DLPACK_HOOK: OnceLock<ForeignDlPackConsumeHook> = OnceLock::new();
static CAPI_DLPACK_HOOK: OnceLock<ForeignDlPackConsumeHook> = OnceLock::new();

pub fn register_foreign_dlpack_hook(hook: ForeignDlPackConsumeHook) {
    let _ = FOREIGN_DLPACK_HOOK.set(hook);
}

pub fn register_capi_dlpack_hook(hook: ForeignDlPackConsumeHook) {
    let _ = CAPI_DLPACK_HOOK.set(hook);
}

/// Heap-allocated context owned by a `pyc`-exported `DLManagedTensor`.
struct ExportedDlPackCtx {
    pub(super) _shape: Box<[i64]>,
    pub(super) _strides: Box<[i64]>,
    pub(super) owner_pyval: Option<PyVal>,
    pub(super) _owned_backing: Option<Arc<Mutex<Vec<u8>>>>,
    pub(super) _dlpack_guard: Option<Arc<DlPackManagedGuard>>,
}

unsafe extern "C" fn pyc_dlpack_deleter(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    // SAFETY: `managed` and `manager_ctx` were allocated via `Box::into_raw` in `export_nd_view_as_dlpack`.
    unsafe {
        let ctx_ptr = (*managed).manager_ctx as *mut ExportedDlPackCtx;
        if !ctx_ptr.is_null() {
            let ctx = Box::from_raw(ctx_ptr);
            if let Some(ow) = ctx.owner_pyval {
                dec_ref(ow);
            }
            drop(ctx);
        }
        drop(Box::from_raw(managed));
    }
}

/// Wraps a raw `DLManagedTensor` pointer as a `pyc` `"PyCapsule"` named `"dltensor"`.
pub fn wrap_dlpack_capsule(managed: *mut DLManagedTensor) -> PyVal {
    let payload = Arc::new(DlPackCapsulePayload {
        managed: Mutex::new(managed as usize),
        name: Mutex::new("dltensor".to_owned()),
    });
    let cap_name_p = Arc::clone(&payload);
    let get_name_fn = make_rt_fn("name", move |_, _| {
        let n = cap_name_p
            .name
            .lock()
            .ok()
            .map(|g| g.clone())
            .unwrap_or_default();
        crate::heap::make_str(n)
    });
    crate::heap::alloc(PyObject::NativeObj {
        type_name: "PyCapsule".to_owned(),
        attrs: vec![("name".to_owned(), get_name_fn)],
        payload: NativePayload(payload),
    })
}

/// Exports an [`NdBufferView`] (plus optional owning `PyVal`) as a standard DLPack `"dltensor"` `PyCapsule`.
pub fn export_nd_view_as_dlpack(view: &NdBufferView, owner_pyval: Option<PyVal>) -> PyVal {
    if let Some(ow) = owner_pyval {
        inc_ref(ow);
    }
    let mut shape_box: Box<[i64]> = view
        .shape
        .iter()
        .map(|&d| d as i64)
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let mut strides_box: Box<[i64]> = view
        .strides_elems
        .iter()
        .map(|&s| s as i64)
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let shape_ptr = if shape_box.is_empty() {
        std::ptr::null_mut()
    } else {
        shape_box.as_mut_ptr()
    };
    let strides_ptr = if strides_box.is_empty() {
        std::ptr::null_mut()
    } else {
        strides_box.as_mut_ptr()
    };

    let ctx = Box::new(ExportedDlPackCtx {
        _shape: shape_box,
        _strides: strides_box,
        owner_pyval,
        _owned_backing: view._owned_backing.clone(),
        _dlpack_guard: view._dlpack_guard.clone(),
    });
    let ctx_raw = Box::into_raw(ctx) as *mut c_void;

    let managed = Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data: view.ptr as *mut c_void,
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim: view.shape.len() as i32,
            dtype: view.dtype.dl_dtype(),
            shape: shape_ptr,
            strides: strides_ptr,
            byte_offset: 0,
        },
        manager_ctx: ctx_raw,
        deleter: Some(pyc_dlpack_deleter),
    });
    wrap_dlpack_capsule(Box::into_raw(managed))
}

/// Consumes a DLPack `"dltensor"` `PyCapsule` (either native `pyc` or foreign CPython `PyCapsule`),
/// renaming it to `"used_dltensor"` per the DLPack contract and returning an [`NdBufferView`].
pub fn consume_dlpack_capsule(cap: PyVal) -> Option<NdBufferView> {
    // 1. Native `pyc` `DlPackCapsulePayload` fast path.
    let native_addr = cap.as_obj().and_then(|oid| {
        crate::arena::with_obj(oid, |o| match o {
            PyObject::NativeObj {
                type_name, payload, ..
            } if type_name == "PyCapsule" => {
                let p = payload.0.downcast_ref::<DlPackCapsulePayload>()?;
                let mut name_g = p.name.lock().ok()?;
                if name_g.as_str() != "dltensor" {
                    return None;
                }
                let mut ptr_g = p.managed.lock().ok()?;
                let addr = *ptr_g;
                if addr == 0 {
                    return None;
                }
                *ptr_g = 0;
                *name_g = "used_dltensor".to_owned();
                Some(addr)
            }
            _ => None,
        })
        .flatten()
    });

    // 2. Fallback: clean-room `pyc-capi` `PyCapsule`, then foreign CPython `PyCapsule`.
    let raw_addr = native_addr
        .or_else(|| CAPI_DLPACK_HOOK.get().and_then(|h| h(cap)))
        .or_else(|| FOREIGN_DLPACK_HOOK.get().and_then(|h| h(cap)))?;
    if raw_addr == 0 {
        return None;
    }

    let guard = Arc::new(DlPackManagedGuard { raw: raw_addr });
    let managed = raw_addr as *const DLManagedTensor;
    // SAFETY: `managed` is a valid `DLManagedTensor` now exclusively owned by `guard`.
    let dl = unsafe { (*managed).dl_tensor };
    if dl.device.device_type != K_DL_CPU || dl.data.is_null() || dl.ndim < 0 {
        return None;
    }
    let dtype = NdDtype::from_dl_dtype(dl.dtype)?;
    let ndim = dl.ndim as usize;
    let shape: Vec<usize> = if ndim == 0 {
        vec![1]
    } else if dl.shape.is_null() {
        return None;
    } else {
        // SAFETY: `dl.shape` has `ndim` valid `i64` entries per DLPack specification.
        let sl = unsafe { std::slice::from_raw_parts(dl.shape, ndim) };
        sl.iter()
            .map(|&d| usize::try_from(d).ok())
            .collect::<Option<Vec<_>>>()?
    };

    let strides_elems: Vec<isize> = if ndim == 0 {
        vec![1]
    } else if dl.strides.is_null() {
        // NULL strides means compact row-major (C-contiguous) layout!
        c_contiguous_strides(&shape)
    } else {
        // SAFETY: `dl.strides` has `ndim` valid `i64` entries (in elements) per DLPack spec.
        let sl = unsafe { std::slice::from_raw_parts(dl.strides, ndim) };
        sl.iter().map(|&s| s as isize).collect()
    };

    let base_ptr = (dl.data as usize).checked_add(dl.byte_offset as usize)?;
    Some(NdBufferView {
        ptr: base_ptr,
        dtype,
        shape,
        strides_elems,
        readonly: false,
        _dlpack_guard: Some(guard),
        _owned_backing: None,
    })
}

pub fn c_contiguous_strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = vec![1isize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(shape[i + 1].max(1) as isize);
    }
    strides
}

/// Payload stored inside a `pyc` zero-copy `NdTensor` (`pyc_dlpack.tensor` / `pyc_dlpack.from_dlpack`).
#[derive(Debug)]
pub struct NdTensorPayload {
    pub ptr: usize,
    pub dtype: NdDtype,
    pub shape: Vec<usize>,
    pub strides_elems: Vec<isize>,
    pub readonly: bool,
    pub backing: Option<Arc<Mutex<Vec<u8>>>>,
    pub dlpack_guard: Option<Arc<DlPackManagedGuard>>,
}

impl NdTensorPayload {
    pub fn as_view(&self) -> NdBufferView {
        NdBufferView {
            ptr: self.ptr,
            dtype: self.dtype,
            shape: self.shape.clone(),
            strides_elems: self.strides_elems.clone(),
            readonly: self.readonly,
            _dlpack_guard: self.dlpack_guard.clone(),
            _owned_backing: self.backing.clone(),
        }
    }
}

/// Acquires a general N-D strided zero-copy [`NdBufferView`] from ANY supported Python object:
/// 1. `NdTensor` (`pyc_dlpack`)
/// 2. Homogeneous `PyList` (`Float64` / `Int64`)
/// 3. `Py_buffer` (`memoryview`, `array.array`, C-ext `Py_buffer`, arbitrary `ndim >= 1` & strides)
/// 4. External DLPack producer implementing `__dlpack__()` & `__dlpack_device__()`!
pub fn acquire_nd_buffer_view(obj: PyVal, writable: bool) -> Option<NdBufferView> {
    let oid = obj.as_obj()?;

    // 1. Direct `NdTensor` or `PyList` fast path.
    let direct = crate::arena::with_obj_mut(oid, |o| match o {
        PyObject::NativeObj {
            type_name, payload, ..
        } if type_name == "NdTensor" => {
            let tp = payload.0.downcast_ref::<NdTensorPayload>()?;
            if writable && tp.readonly {
                return None;
            }
            Some(tp.as_view())
        }
        PyObject::List(pl) => match &mut pl.storage {
            ListStorage::Float64(vec) => Some(NdBufferView {
                ptr: if vec.is_empty() {
                    8
                } else {
                    vec.as_mut_ptr() as usize
                },
                dtype: NdDtype::F64,
                shape: vec![vec.len()],
                strides_elems: vec![1],
                readonly: false,
                _dlpack_guard: None,
                _owned_backing: None,
            }),
            ListStorage::Int64(vec) => Some(NdBufferView {
                ptr: if vec.is_empty() {
                    8
                } else {
                    vec.as_mut_ptr() as usize
                },
                dtype: NdDtype::I64,
                shape: vec![vec.len()],
                strides_elems: vec![1],
                readonly: false,
                _dlpack_guard: None,
                _owned_backing: None,
            }),
            _ => None,
        },
        _ => None,
    })
    .flatten();
    if let Some(v) = direct {
        return Some(v);
    }

    // 2. Buffer Protocol path (`memoryview`, `array.array`, C-API `Py_buffer`, arbitrary N-D & strides).
    if let Some(bv) = acquire_buffer_view_nocopy(obj)
        && !(writable && bv.readonly)
        && bv.ptr != 0
        && bv.suboffsets.is_empty()
        && let Some(dtype) = NdDtype::from_format(&bv.format, bv.itemsize)
    {
        let itemsize = dtype.itemsize() as isize;
        let shape: Vec<usize> = if bv.ndim == 0 {
            vec![1]
        } else {
            bv.shape
                .iter()
                .map(|&d| usize::try_from(d).ok())
                .collect::<Option<Vec<_>>>()?
        };
        let strides_elems: Option<Vec<isize>> = if bv.ndim == 0 {
            Some(vec![1])
        } else if bv.strides.len() == shape.len() {
            bv.strides
                .iter()
                .map(|&s| (s % itemsize == 0).then_some(s / itemsize))
                .collect()
        } else {
            Some(c_contiguous_strides(&shape))
        };
        if let Some(strides_elems) = strides_elems {
            return Some(NdBufferView {
                ptr: bv.ptr,
                dtype,
                shape,
                strides_elems,
                readonly: bv.readonly,
                _dlpack_guard: None,
                _owned_backing: None,
            });
        }
    }

    // 3. External DLPack producer (`__dlpack__` + `__dlpack_device__`).
    let is_obj_or_native = crate::arena::with_obj(oid, |o| {
        matches!(o, PyObject::NativeObj { .. } | PyObject::Instance(_))
    })
    .unwrap_or(false);
    if !is_obj_or_native {
        return None;
    }

    // Verify CPU device via `__dlpack_device__()` if present.
    let dev_fn = ops::py_getattr(obj, "__dlpack_device__");
    if has_exc() {
        clear_exc();
        return None;
    }
    let dev_tup = call_value(dev_fn, &[], &[]);
    if has_exc() {
        clear_exc();
        return None;
    }
    let dev_type = dev_tup.as_obj().and_then(|tid| {
        crate::arena::with_obj(tid, |o| match o {
            PyObject::Tuple(elts) => elts.first().and_then(|&v| crate::heap::as_i64(v)),
            _ => None,
        })
        .flatten()
    });
    if dev_type != Some(i64::from(K_DL_CPU)) {
        return None;
    }

    let dl_fn = ops::py_getattr(obj, "__dlpack__");
    if has_exc() {
        clear_exc();
        return None;
    }
    let cap = call_value(dl_fn, &[], &[]);
    if has_exc() {
        clear_exc();
        return None;
    }
    consume_dlpack_capsule(cap)
}
