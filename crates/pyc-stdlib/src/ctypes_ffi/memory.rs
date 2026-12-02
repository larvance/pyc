//! Struct layout registry, `CMemObj`, and typed memory read/write.

#[allow(unused_imports)]
use super::*;

pub(super) static STRUCT_LAYOUTS: OnceLock<Mutex<HashMap<ObjId, Arc<StructLayout>>>> =
    OnceLock::new();

pub(super) fn struct_layouts() -> &'static Mutex<HashMap<ObjId, Arc<StructLayout>>> {
    STRUCT_LAYOUTS.get_or_init(|| Mutex::new(HashMap::new()))
}

// =========================================================================
// Pinned C Memory Storage (Owned & Raw Pointer Views)
// =========================================================================

#[derive(Clone)]
pub(super) struct PinnedBuf {
    pub(super) _inner: Arc<Mutex<Box<[u8]>>>,
    pub(super) addr: usize,
    pub(super) len: usize,
}

impl PinnedBuf {
    pub(super) fn new_zeroed(len: usize) -> Self {
        let mut bx = vec![0u8; len.max(1)].into_boxed_slice();
        let addr = bx.as_mut_ptr() as usize;
        Self {
            _inner: Arc::new(Mutex::new(bx)),
            addr,
            len,
        }
    }

    pub(super) fn from_vec(mut v: Vec<u8>) -> Self {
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
pub(super) struct CMemObj {
    pub(super) spec: Arc<CTypeSpec>,
    pub(super) base_addr: usize,
    pub(super) size: usize,
    pub(super) _owner: Option<PinnedBuf>,
}

impl CMemObj {
    pub(super) fn new_owned(spec: Arc<CTypeSpec>) -> Self {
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

    pub(super) fn from_bytes(spec: Arc<CTypeSpec>, bytes: Vec<u8>) -> Self {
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

    pub(super) fn view_at(spec: Arc<CTypeSpec>, addr: usize, owner: Option<PinnedBuf>) -> Self {
        let sz = spec.size_bytes();
        Self {
            spec,
            base_addr: addr,
            size: sz,
            _owner: owner,
        }
    }

    pub(super) fn read_slice(&self, offset: usize, len: usize) -> Vec<u8> {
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

    pub(super) fn write_slice(&self, offset: usize, data: &[u8]) {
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
pub(super) struct ByRefObj {
    pub(super) addr: usize,
    pub(super) _owner: Option<PinnedBuf>,
}

#[derive(Clone)]
pub(super) struct CTypeObj(pub(super) Arc<CTypeSpec>);

// =========================================================================
// Scalar & Compound Read/Write Helpers
// =========================================================================

pub(super) fn read_scalar_bytes(kind: CTypeKind, b: &[u8]) -> PyVal {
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

pub(super) fn unwrap_c_val(v: PyVal) -> PyVal {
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

pub(super) fn extract_raw_addr(v: PyVal) -> Option<usize> {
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

pub(super) fn extract_mem_from_py(v: PyVal) -> Option<CMemObj> {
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

pub(super) fn write_scalar_to_slot(
    kind: CTypeKind,
    val: PyVal,
    keepalive: &mut Vec<CString>,
) -> [u8; 8] {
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

pub(super) fn read_value_at(spec: &Arc<CTypeSpec>, addr: usize, owner: Option<PinnedBuf>) -> PyVal {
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

pub(super) fn write_value_at(spec: &Arc<CTypeSpec>, addr: usize, val: PyVal) -> Result<(), String> {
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

pub(super) fn read_field_from_mem(mem: &CMemObj, fl: &FieldLayout) -> PyVal {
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

pub(super) fn write_field_to_mem(
    mem: &CMemObj,
    fl: &FieldLayout,
    val: PyVal,
) -> Result<(), String> {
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
