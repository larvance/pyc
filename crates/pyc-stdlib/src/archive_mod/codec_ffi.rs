//! Low-level FFI/OS shim submodule `codec_ffi`.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

const RTLD_LAZY: c_int = 1;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

unsafe fn open_any(names: &[&CStr]) -> *mut c_void {
    for &n in names {
        let h = unsafe { dlopen(n.as_ptr(), RTLD_LAZY) };
        if !h.is_null() {
            return h;
        }
    }
    std::ptr::null_mut()
}

unsafe fn sym(handle: *mut c_void, name: &CStr) -> Option<*mut c_void> {
    let p = unsafe { dlsym(handle, name.as_ptr()) };
    if p.is_null() { None } else { Some(p) }
}

// ---- libbz2 ----
type Bz2CompressFn = unsafe extern "C" fn(
    *mut c_char,
    *mut c_uint,
    *mut c_char,
    c_uint,
    c_int,
    c_int,
    c_int,
) -> c_int;
type Bz2DecompressFn =
    unsafe extern "C" fn(*mut c_char, *mut c_uint, *mut c_char, c_uint, c_int, c_int) -> c_int;

struct Bz2Api {
    compress: Bz2CompressFn,
    decompress: Bz2DecompressFn,
}
unsafe impl Send for Bz2Api {}
unsafe impl Sync for Bz2Api {}

fn load_bz2() -> Option<&'static Bz2Api> {
    static API: OnceLock<Option<Bz2Api>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        let h = open_any(&[c"libbz2.so.1.0", c"libbz2.so.1", c"libbz2.so"]);
        if h.is_null() {
            return None;
        }
        let compress =
            std::mem::transmute::<*mut c_void, Bz2CompressFn>(sym(h, c"BZ2_bzBuffToBuffCompress")?);
        let decompress = std::mem::transmute::<*mut c_void, Bz2DecompressFn>(sym(
            h,
            c"BZ2_bzBuffToBuffDecompress",
        )?);
        Some(Bz2Api {
            compress,
            decompress,
        })
    })
    .as_ref()
}

pub(crate) fn bz2_compress(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    let Some(api) = load_bz2() else {
        return Err("libbz2.so.1.0 not available".to_owned());
    };
    let lvl = level.clamp(1, 9) as c_int;
    let mut cap = data.len() + data.len() / 100 + 600 + 128;
    loop {
        let mut out = vec![0u8; cap];
        let mut dest_len = out.len() as c_uint;
        let rc = unsafe {
            (api.compress)(
                out.as_mut_ptr().cast::<c_char>(),
                &mut dest_len,
                data.as_ptr() as *mut c_char,
                data.len() as c_uint,
                lvl,
                0,
                0,
            )
        };
        if rc == 0 {
            out.truncate(dest_len as usize);
            return Ok(out);
        }
        if rc == -8 {
            // BZ_OUTBUFF_FULL
            cap = cap.saturating_mul(2);
            continue;
        }
        return Err(format!("bz2 compress error {rc}"));
    }
}

pub(crate) fn bz2_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let Some(api) = load_bz2() else {
        return Err("libbz2.so.1.0 not available".to_owned());
    };
    let mut cap = data.len().saturating_mul(4).max(1024);
    loop {
        let mut out = vec![0u8; cap];
        let mut dest_len = out.len() as c_uint;
        let rc = unsafe {
            (api.decompress)(
                out.as_mut_ptr().cast::<c_char>(),
                &mut dest_len,
                data.as_ptr() as *mut c_char,
                data.len() as c_uint,
                0,
                0,
            )
        };
        if rc == 0 {
            out.truncate(dest_len as usize);
            return Ok(out);
        }
        if rc == -8 {
            cap = cap.saturating_mul(2);
            continue;
        }
        return Err(format!("bz2 decompress error {rc}"));
    }
}

// ---- liblzma ----
type LzmaEasyBufEncodeFn = unsafe extern "C" fn(
    u32,
    c_int,
    *const c_void,
    *const u8,
    usize,
    *mut u8,
    *mut usize,
    usize,
) -> c_int;
type LzmaStreamBufBoundFn = unsafe extern "C" fn(usize) -> usize;
type LzmaStreamBufDecodeFn = unsafe extern "C" fn(
    *mut u64,
    u32,
    *const c_void,
    *const u8,
    *mut usize,
    usize,
    *mut u8,
    *mut usize,
    usize,
) -> c_int;

struct LzmaApi {
    encode: LzmaEasyBufEncodeFn,
    bound: LzmaStreamBufBoundFn,
    decode: LzmaStreamBufDecodeFn,
}
unsafe impl Send for LzmaApi {}
unsafe impl Sync for LzmaApi {}

fn load_lzma() -> Option<&'static LzmaApi> {
    static API: OnceLock<Option<LzmaApi>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        let h = open_any(&[c"liblzma.so.5", c"liblzma.so"]);
        if h.is_null() {
            return None;
        }
        let encode = std::mem::transmute::<*mut c_void, LzmaEasyBufEncodeFn>(sym(
            h,
            c"lzma_easy_buffer_encode",
        )?);
        let bound = std::mem::transmute::<*mut c_void, LzmaStreamBufBoundFn>(sym(
            h,
            c"lzma_stream_buffer_bound",
        )?);
        let decode = std::mem::transmute::<*mut c_void, LzmaStreamBufDecodeFn>(sym(
            h,
            c"lzma_stream_buffer_decode",
        )?);
        Some(LzmaApi {
            encode,
            bound,
            decode,
        })
    })
    .as_ref()
}

pub(crate) fn lzma_compress(data: &[u8], preset: u32, check: i32) -> Result<Vec<u8>, String> {
    let Some(api) = load_lzma() else {
        return Err("liblzma.so.5 not available".to_owned());
    };
    let bound = unsafe { (api.bound)(data.len()) }.max(128);
    let mut out = vec![0u8; bound];
    let mut out_pos = 0usize;
    let rc = unsafe {
        (api.encode)(
            preset.min(9),
            check as c_int,
            std::ptr::null(),
            data.as_ptr(),
            data.len(),
            out.as_mut_ptr(),
            &mut out_pos,
            out.len(),
        )
    };
    if rc != 0 {
        return Err(format!("lzma compress error {rc}"));
    }
    out.truncate(out_pos);
    Ok(out)
}

pub(crate) fn lzma_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let Some(api) = load_lzma() else {
        return Err("liblzma.so.5 not available".to_owned());
    };
    let mut cap = data.len().saturating_mul(4).max(1024);
    loop {
        let mut out = vec![0u8; cap];
        let mut memlimit = u64::MAX;
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let rc = unsafe {
            (api.decode)(
                &mut memlimit,
                0x08, // LZMA_CONCATENATED
                std::ptr::null(),
                data.as_ptr(),
                &mut in_pos,
                data.len(),
                out.as_mut_ptr(),
                &mut out_pos,
                out.len(),
            )
        };
        if rc == 0 {
            out.truncate(out_pos);
            return Ok(out);
        }
        if rc == 10 {
            // LZMA_BUF_ERROR
            cap = cap.saturating_mul(2);
            continue;
        }
        return Err(format!("lzma decompress error {rc}"));
    }
}

// ---- libzstd ----
#[repr(C)]
struct ZstdInBuffer {
    src: *const c_void,
    size: usize,
    pos: usize,
}
#[repr(C)]
struct ZstdOutBuffer {
    dst: *mut c_void,
    size: usize,
    pos: usize,
}

type ZstdCompressFn =
    unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, c_int) -> usize;
type ZstdCompressBoundFn = unsafe extern "C" fn(usize) -> usize;
type ZstdGetFrameContentSizeFn = unsafe extern "C" fn(*const c_void, usize) -> u64;
type ZstdDecompressFn = unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize) -> usize;
type ZstdIsErrorFn = unsafe extern "C" fn(usize) -> c_uint;
type ZstdGetErrorNameFn = unsafe extern "C" fn(usize) -> *const c_char;
type ZstdCreateDStreamFn = unsafe extern "C" fn() -> *mut c_void;
type ZstdFreeDStreamFn = unsafe extern "C" fn(*mut c_void) -> usize;
type ZstdInitDStreamFn = unsafe extern "C" fn(*mut c_void) -> usize;
type ZstdDecompressStreamFn =
    unsafe extern "C" fn(*mut c_void, *mut ZstdOutBuffer, *mut ZstdInBuffer) -> usize;

struct ZstdApi {
    compress: ZstdCompressFn,
    compress_bound: ZstdCompressBoundFn,
    get_frame_size: ZstdGetFrameContentSizeFn,
    decompress: ZstdDecompressFn,
    is_error: ZstdIsErrorFn,
    error_name: ZstdGetErrorNameFn,
    create_dstream: ZstdCreateDStreamFn,
    free_dstream: ZstdFreeDStreamFn,
    init_dstream: ZstdInitDStreamFn,
    decompress_stream: ZstdDecompressStreamFn,
}
unsafe impl Send for ZstdApi {}
unsafe impl Sync for ZstdApi {}

fn load_zstd() -> Option<&'static ZstdApi> {
    static API: OnceLock<Option<ZstdApi>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        let h = open_any(&[c"libzstd.so.1", c"libzstd.so"]);
        if h.is_null() {
            return None;
        }
        Some(ZstdApi {
            compress: std::mem::transmute::<*mut c_void, ZstdCompressFn>(sym(h, c"ZSTD_compress")?),
            compress_bound: std::mem::transmute::<*mut c_void, ZstdCompressBoundFn>(sym(
                h,
                c"ZSTD_compressBound",
            )?),
            get_frame_size: std::mem::transmute::<*mut c_void, ZstdGetFrameContentSizeFn>(sym(
                h,
                c"ZSTD_getFrameContentSize",
            )?),
            decompress: std::mem::transmute::<*mut c_void, ZstdDecompressFn>(sym(
                h,
                c"ZSTD_decompress",
            )?),
            is_error: std::mem::transmute::<*mut c_void, ZstdIsErrorFn>(sym(h, c"ZSTD_isError")?),
            error_name: std::mem::transmute::<*mut c_void, ZstdGetErrorNameFn>(sym(
                h,
                c"ZSTD_getErrorName",
            )?),
            create_dstream: std::mem::transmute::<*mut c_void, ZstdCreateDStreamFn>(sym(
                h,
                c"ZSTD_createDStream",
            )?),
            free_dstream: std::mem::transmute::<*mut c_void, ZstdFreeDStreamFn>(sym(
                h,
                c"ZSTD_freeDStream",
            )?),
            init_dstream: std::mem::transmute::<*mut c_void, ZstdInitDStreamFn>(sym(
                h,
                c"ZSTD_initDStream",
            )?),
            decompress_stream: std::mem::transmute::<*mut c_void, ZstdDecompressStreamFn>(sym(
                h,
                c"ZSTD_decompressStream",
            )?),
        })
    })
    .as_ref()
}

pub(crate) fn zstd_compress(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    let Some(api) = load_zstd() else {
        return Err("libzstd.so.1 not available".to_owned());
    };
    unsafe {
        let bound = (api.compress_bound)(data.len()).max(64);
        let mut out = vec![0u8; bound];
        let n = (api.compress)(
            out.as_mut_ptr().cast::<c_void>(),
            out.len(),
            data.as_ptr().cast::<c_void>(),
            data.len(),
            level as c_int,
        );
        if (api.is_error)(n) != 0 {
            let msg = CStr::from_ptr((api.error_name)(n)).to_string_lossy();
            return Err(format!("zstd compress error: {msg}"));
        }
        out.truncate(n);
        Ok(out)
    }
}

pub(crate) fn zstd_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let Some(api) = load_zstd() else {
        return Err("libzstd.so.1 not available".to_owned());
    };
    const CONTENTSIZE_UNKNOWN: u64 = u64::MAX;
    const CONTENTSIZE_ERROR: u64 = u64::MAX - 1;
    unsafe {
        let fsize = (api.get_frame_size)(data.as_ptr().cast::<c_void>(), data.len());
        if fsize == CONTENTSIZE_ERROR {
            return Err("not a valid zstd frame".to_owned());
        }
        if fsize != CONTENTSIZE_UNKNOWN && fsize <= 256 * 1024 * 1024 {
            let mut out = vec![0u8; fsize as usize];
            let n = (api.decompress)(
                out.as_mut_ptr().cast::<c_void>(),
                out.len(),
                data.as_ptr().cast::<c_void>(),
                data.len(),
            );
            if (api.is_error)(n) != 0 {
                let msg = CStr::from_ptr((api.error_name)(n)).to_string_lossy();
                return Err(format!("zstd decompress error: {msg}"));
            }
            out.truncate(n);
            return Ok(out);
        }
        // Streaming fallback for frames with unknown content size (e.g. CPython streamed zstd).
        let ds = (api.create_dstream)();
        if ds.is_null() {
            return Err("failed to allocate ZSTD_DStream".to_owned());
        }
        let _ = (api.init_dstream)(ds);
        let mut in_buf = ZstdInBuffer {
            src: data.as_ptr().cast::<c_void>(),
            size: data.len(),
            pos: 0,
        };
        let mut out = Vec::new();
        let mut chunk = [0u8; 32_768];
        while in_buf.pos < in_buf.size {
            let mut out_buf = ZstdOutBuffer {
                dst: chunk.as_mut_ptr().cast::<c_void>(),
                size: chunk.len(),
                pos: 0,
            };
            let rc = (api.decompress_stream)(ds, &mut out_buf, &mut in_buf);
            if (api.is_error)(rc) != 0 {
                let msg = CStr::from_ptr((api.error_name)(rc))
                    .to_string_lossy()
                    .into_owned();
                let _ = (api.free_dstream)(ds);
                return Err(format!("zstd decompress error: {msg}"));
            }
            out.extend_from_slice(&chunk[..out_buf.pos]);
            if rc == 0 && in_buf.pos < in_buf.size {
                let _ = (api.init_dstream)(ds);
            }
        }
        let _ = (api.free_dstream)(ds);
        Ok(out)
    }
}
