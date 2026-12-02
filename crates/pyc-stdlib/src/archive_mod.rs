//! Phase 33 Compression & Archive Stdlib: `gzip`, `bz2`, `lzma`, `compression` /
//! `compression.zstd` (Python 3.14 PEP 784), `zipfile`, and `tarfile`.
//!
//! Dynamic system FFI (`libbz2`, `liblzma`, `libzstd`) is strictly isolated inside `codec_ffi`;
//! `gzip`, `zipfile`, and `tarfile` are 100% pure safe Rust.

use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

use pyc_rt::fmt;
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::zlib_ffi::{crc32_bytes, zlib_compress_wbits, zlib_decompress_wbits};
use crate::{
    as_bytes_exact, as_i64, as_str_exact, ensure_exc_subclass, extract_payload, kw_get, make_fn,
    make_module, make_native_obj, make_native_obj_with, py_bytes_val, py_int_val, py_io_err,
    py_list_val, py_str_val, raise_exc,
};

// =========================================================================
// Isolated Dynamic Codec FFI (`libbz2`, `liblzma`, `libzstd`)
// =========================================================================

#[allow(unsafe_code)]
mod codec_ffi {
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
            let compress = std::mem::transmute::<*mut c_void, Bz2CompressFn>(sym(
                h,
                c"BZ2_bzBuffToBuffCompress",
            )?);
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
                compress: std::mem::transmute::<*mut c_void, ZstdCompressFn>(sym(
                    h,
                    c"ZSTD_compress",
                )?),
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
                is_error: std::mem::transmute::<*mut c_void, ZstdIsErrorFn>(sym(
                    h,
                    c"ZSTD_isError",
                )?),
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
}

// =========================================================================
// Generic Compressed File Stream Wrapper (`GzipFile`, `BZ2File`, `LZMAFile`, `ZstdFile`)
// =========================================================================

#[derive(Clone, Copy)]
enum CodecKind {
    Gzip,
    Bz2,
    Lzma,
    Zstd,
}

fn codec_compress(kind: CodecKind, data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    match kind {
        CodecKind::Gzip => zlib_compress_wbits(data, level, 31),
        CodecKind::Bz2 => codec_ffi::bz2_compress(data, level),
        CodecKind::Lzma => codec_ffi::lzma_compress(data, level.clamp(0, 9) as u32, 4),
        CodecKind::Zstd => codec_ffi::zstd_compress(data, level),
    }
}

fn codec_decompress(kind: CodecKind, data: &[u8]) -> Result<Vec<u8>, String> {
    match kind {
        CodecKind::Gzip => zlib_decompress_wbits(data, 47),
        CodecKind::Bz2 => codec_ffi::bz2_decompress(data),
        CodecKind::Lzma => codec_ffi::lzma_decompress(data),
        CodecKind::Zstd => codec_ffi::zstd_decompress(data),
    }
}

fn open_compressed_file(
    kind: CodecKind,
    type_name: &'static str,
    err_exc: &'static str,
    filename: String,
    mode: &str,
    level: i32,
) -> PyVal {
    let is_write = mode.contains('w') || mode.contains('a') || mode.contains('x');
    let is_text = mode.contains('t');

    struct StreamState {
        filename: String,
        is_write: bool,
        is_text: bool,
        level: i32,
        kind: CodecKind,
        buf: Vec<u8>,
        pos: usize,
        closed: bool,
    }

    let initial_buf = if is_write {
        Vec::new()
    } else {
        let raw = match std::fs::read(&filename) {
            Ok(b) => b,
            Err(e) => return py_io_err(&e),
        };
        match codec_decompress(kind, &raw) {
            Ok(b) => b,
            Err(e) => return raise_exc(err_exc, e),
        }
    };

    let st = Arc::new(Mutex::new(StreamState {
        filename,
        is_write,
        is_text,
        level,
        kind,
        buf: initial_buf,
        pos: 0,
        closed: false,
    }));
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let s = Arc::clone(&st);
    let read_fn = make_fn("read", move |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(-1);
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "compressed file lock poisoned");
        };
        let slice = if n < 0 {
            let out = g.buf[g.pos..].to_vec();
            g.pos = g.buf.len();
            out
        } else {
            let end = (g.pos + n as usize).min(g.buf.len());
            let out = g.buf[g.pos..end].to_vec();
            g.pos = end;
            out
        };
        if g.is_text {
            py_str_val(String::from_utf8_lossy(&slice).into_owned())
        } else {
            py_bytes_val(slice)
        }
    });

    let s = Arc::clone(&st);
    let write_fn = make_fn("write", move |args, _| {
        let Some(&arg) = args.first() else {
            return raise_exc("TypeError", "write() missing argument");
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "compressed file lock poisoned");
        };
        if !g.is_write {
            return raise_exc("OSError", "file not open for writing");
        }
        if g.is_text {
            let Some(txt) = as_str_exact(arg) else {
                return raise_exc("TypeError", "write() argument must be str");
            };
            let n = txt.chars().count();
            g.buf.extend_from_slice(txt.as_bytes());
            py_int_val(n as i64)
        } else {
            let Some(b) = as_bytes_exact(arg) else {
                return raise_exc("TypeError", "a bytes-like object is required");
            };
            let n = b.len();
            g.buf.extend_from_slice(&b);
            py_int_val(n as i64)
        }
    });

    let flush_and_close = move |st_arc: &Arc<Mutex<StreamState>>| -> Result<(), String> {
        let Ok(mut g) = st_arc.lock() else {
            return Ok(());
        };
        if g.closed {
            return Ok(());
        }
        g.closed = true;
        if g.is_write {
            let compressed = codec_compress(g.kind, &g.buf, g.level)?;
            std::fs::write(&g.filename, compressed).map_err(|e| e.to_string())?;
        }
        Ok(())
    };

    let s = Arc::clone(&st);
    let close_fn = make_fn("close", move |_, _| {
        if let Err(e) = flush_and_close(&s) {
            return raise_exc("OSError", e);
        }
        PyVal::NONE
    });

    let sr = Arc::clone(&self_ref);
    let enter_fn = make_fn("__enter__", move |_, _| {
        sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let s = Arc::clone(&st);
    let exit_fn = make_fn("__exit__", move |_, _| {
        let _ = flush_and_close(&s);
        PyVal::FALSE
    });

    let obj = make_native_obj(
        type_name,
        vec![
            ("read".to_owned(), read_fn),
            ("write".to_owned(), write_fn),
            ("close".to_owned(), close_fn),
            ("__enter__".to_owned(), enter_fn),
            ("__exit__".to_owned(), exit_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

// =========================================================================
// `gzip`, `bz2`, `lzma`, `compression` / `compression.zstd` Module Builders
// =========================================================================

pub(crate) fn build_gzip_module() -> PyVal {
    let bad_gzip = ensure_exc_subclass("BadGzipFile", "OSError");

    let compress_fn = make_fn("compress", |args, kw| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let level = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "compresslevel"))
            .and_then(as_i64)
            .unwrap_or(9) as i32;
        match zlib_compress_wbits(&data, level, 31) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("OSError", e),
        }
    });

    let decompress_fn = make_fn("decompress", |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        match zlib_decompress_wbits(&data, 47) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("BadGzipFile", e),
        }
    });

    let open_fn = make_fn("open", |args, kw| {
        let Some(fname) = args.first().map(|&v| fmt::py_str(v)) else {
            return raise_exc("TypeError", "gzip.open() missing filename");
        };
        let mode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "mode"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "rb".to_owned());
        let level = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "compresslevel"))
            .and_then(as_i64)
            .unwrap_or(9) as i32;
        open_compressed_file(
            CodecKind::Gzip,
            "GzipFile",
            "BadGzipFile",
            fname,
            &mode,
            level,
        )
    });

    make_module(
        "gzip",
        vec![
            ("compress".to_owned(), compress_fn),
            ("decompress".to_owned(), decompress_fn),
            ("open".to_owned(), open_fn),
            ("GzipFile".to_owned(), open_fn),
            ("BadGzipFile".to_owned(), bad_gzip),
        ],
    )
}

pub(crate) fn build_bz2_module(name: &str) -> PyVal {
    let compress_fn = make_fn("compress", |args, kw| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let level = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "compresslevel"))
            .and_then(as_i64)
            .unwrap_or(9) as i32;
        match codec_ffi::bz2_compress(&data, level) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("OSError", e),
        }
    });
    let decompress_fn = make_fn("decompress", |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        match codec_ffi::bz2_decompress(&data) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("OSError", e),
        }
    });
    let open_fn = make_fn("open", |args, kw| {
        let Some(fname) = args.first().map(|&v| fmt::py_str(v)) else {
            return raise_exc("TypeError", "bz2.open() missing filename");
        };
        let mode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "mode"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "rb".to_owned());
        let level = kw_get(kw, "compresslevel").and_then(as_i64).unwrap_or(9) as i32;
        open_compressed_file(CodecKind::Bz2, "BZ2File", "OSError", fname, &mode, level)
    });

    let comp_ctor = make_fn("BZ2Compressor", |args, kw| {
        let level = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "compresslevel"))
            .and_then(as_i64)
            .unwrap_or(9) as i32;
        let buf = Arc::new(Mutex::new((Vec::<u8>::new(), false)));
        let b1 = Arc::clone(&buf);
        let c_fn = make_fn("compress", move |cargs, _| {
            let Some(data) = cargs.first().and_then(|&v| as_bytes_exact(v)) else {
                return raise_exc("TypeError", "a bytes-like object is required");
            };
            if let Ok(mut g) = b1.lock() {
                if g.1 {
                    return raise_exc("ValueError", "Compressor has been flushed");
                }
                g.0.extend_from_slice(&data);
            }
            py_bytes_val(Vec::new())
        });
        let b2 = Arc::clone(&buf);
        let f_fn = make_fn("flush", move |_, _| {
            let raw = match b2.lock() {
                Ok(mut g) => {
                    if g.1 {
                        return raise_exc("ValueError", "Repeated call to flush()");
                    }
                    g.1 = true;
                    std::mem::take(&mut g.0)
                }
                Err(_) => return raise_exc("OSError", "compressor lock poisoned"),
            };
            match codec_ffi::bz2_compress(&raw, level) {
                Ok(b) => py_bytes_val(b),
                Err(e) => raise_exc("OSError", e),
            }
        });
        make_native_obj(
            "BZ2Compressor",
            vec![("compress".to_owned(), c_fn), ("flush".to_owned(), f_fn)],
        )
    });

    let decomp_ctor = make_fn("BZ2Decompressor", |_, _| {
        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let b1 = Arc::clone(&buf);
        let d_fn = make_fn("decompress", move |dargs, _| {
            let Some(data) = dargs.first().and_then(|&v| as_bytes_exact(v)) else {
                return raise_exc("TypeError", "a bytes-like object is required");
            };
            let full = match b1.lock() {
                Ok(mut g) => {
                    g.extend_from_slice(&data);
                    g.clone()
                }
                Err(_) => return raise_exc("OSError", "decompressor lock poisoned"),
            };
            match codec_ffi::bz2_decompress(&full) {
                Ok(out) => {
                    if let Ok(mut g) = b1.lock() {
                        g.clear();
                    }
                    py_bytes_val(out)
                }
                Err(e) => raise_exc("OSError", e),
            }
        });
        make_native_obj("BZ2Decompressor", vec![("decompress".to_owned(), d_fn)])
    });

    make_module(
        name,
        vec![
            ("compress".to_owned(), compress_fn),
            ("decompress".to_owned(), decompress_fn),
            ("open".to_owned(), open_fn),
            ("BZ2File".to_owned(), open_fn),
            ("BZ2Compressor".to_owned(), comp_ctor),
            ("BZ2Decompressor".to_owned(), decomp_ctor),
        ],
    )
}

pub(crate) fn build_lzma_module(name: &str) -> PyVal {
    let lzma_err = ensure_exc_subclass("LZMAError", "Exception");

    let compress_fn = make_fn("compress", |args, kw| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let preset = kw_get(kw, "preset").and_then(as_i64).unwrap_or(6) as u32;
        let check = kw_get(kw, "check").and_then(as_i64).unwrap_or(4) as i32;
        match codec_ffi::lzma_compress(&data, preset, check) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("LZMAError", e),
        }
    });
    let decompress_fn = make_fn("decompress", |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        match codec_ffi::lzma_decompress(&data) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("LZMAError", e),
        }
    });
    let open_fn = make_fn("open", |args, kw| {
        let Some(fname) = args.first().map(|&v| fmt::py_str(v)) else {
            return raise_exc("TypeError", "lzma.open() missing filename");
        };
        let mode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "mode"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "rb".to_owned());
        let preset = kw_get(kw, "preset").and_then(as_i64).unwrap_or(6) as i32;
        open_compressed_file(
            CodecKind::Lzma,
            "LZMAFile",
            "LZMAError",
            fname,
            &mode,
            preset,
        )
    });

    make_module(
        name,
        vec![
            ("compress".to_owned(), compress_fn),
            ("decompress".to_owned(), decompress_fn),
            ("open".to_owned(), open_fn),
            ("LZMAFile".to_owned(), open_fn),
            ("LZMAError".to_owned(), lzma_err),
            ("FORMAT_AUTO".to_owned(), py_int_val(0)),
            ("FORMAT_XZ".to_owned(), py_int_val(1)),
            ("FORMAT_ALONE".to_owned(), py_int_val(2)),
            ("CHECK_NONE".to_owned(), py_int_val(0)),
            ("CHECK_CRC32".to_owned(), py_int_val(1)),
            ("CHECK_CRC64".to_owned(), py_int_val(4)),
            ("CHECK_SHA256".to_owned(), py_int_val(10)),
        ],
    )
}

pub(crate) fn build_zstd_module(name: &str) -> PyVal {
    let zstd_err = ensure_exc_subclass("ZstdError", "Exception");

    let compress_fn = make_fn("compress", |args, kw| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let level = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "level"))
            .and_then(as_i64)
            .unwrap_or(3) as i32;
        match codec_ffi::zstd_compress(&data, level) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("ZstdError", e),
        }
    });
    let decompress_fn = make_fn("decompress", |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        match codec_ffi::zstd_decompress(&data) {
            Ok(b) => py_bytes_val(b),
            Err(e) => raise_exc("ZstdError", e),
        }
    });
    let open_fn = make_fn("open", |args, kw| {
        let Some(fname) = args.first().map(|&v| fmt::py_str(v)) else {
            return raise_exc("TypeError", "zstd.open() missing filename");
        };
        let mode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "mode"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "rb".to_owned());
        let level = kw_get(kw, "level").and_then(as_i64).unwrap_or(3) as i32;
        open_compressed_file(
            CodecKind::Zstd,
            "ZstdFile",
            "ZstdError",
            fname,
            &mode,
            level,
        )
    });

    make_module(
        name,
        vec![
            ("compress".to_owned(), compress_fn),
            ("decompress".to_owned(), decompress_fn),
            ("open".to_owned(), open_fn),
            ("ZstdFile".to_owned(), open_fn),
            ("ZstdError".to_owned(), zstd_err),
        ],
    )
}

pub(crate) fn build_compression_pkg_module() -> PyVal {
    let zstd_mod = build_zstd_module("compression.zstd");
    let gzip_mod = build_gzip_module();
    let bz2_mod = build_bz2_module("compression.bz2");
    let lzma_mod = build_lzma_module("compression.lzma");
    let zlib_mod = crate::zlib_ffi::build_zlib_module();
    make_module(
        "compression",
        vec![
            ("zstd".to_owned(), zstd_mod),
            ("gzip".to_owned(), gzip_mod),
            ("bz2".to_owned(), bz2_mod),
            ("lzma".to_owned(), lzma_mod),
            ("zlib".to_owned(), zlib_mod),
        ],
    )
}

// =========================================================================
// Pure-Safe `zipfile` (PKZIP Binary Interop: Stored + Raw Deflate)
// =========================================================================

const ZIP_STORED: i64 = 0;
const ZIP_DEFLATED: i64 = 8;

#[derive(Clone)]
struct ZipEntry {
    filename: String,
    compress_type: u16,
    crc: u32,
    compress_size: u32,
    file_size: u32,
    compressed_data: Vec<u8>,
}

fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let arr: [u8; 2] = b.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let arr: [u8; 4] = b.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn parse_zip_bytes(data: &[u8]) -> Result<Vec<ZipEntry>, String> {
    if data.len() < 22 {
        return Err("File is not a zip file".to_owned());
    }
    // Locate EOCD signature `PK\x05\x06` scanning backwards from end.
    let min_pos = data.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for p in (min_pos..=data.len() - 22).rev() {
        if &data[p..p + 4] == b"PK\x05\x06" {
            eocd_pos = Some(p);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "File is not a zip file".to_owned())?;
    let total_entries = read_u16_le(data, eocd + 10).ok_or("corrupt EOCD")? as usize;
    let cd_offset = read_u32_le(data, eocd + 16).ok_or("corrupt EOCD")? as usize;

    let mut entries = Vec::with_capacity(total_entries);
    let mut pos = cd_offset;
    for _ in 0..total_entries {
        if data.get(pos..pos + 4) != Some(b"PK\x01\x02") {
            return Err("Bad magic number for central directory".to_owned());
        }
        let method = read_u16_le(data, pos + 10).ok_or("corrupt CD")?;
        let crc = read_u32_le(data, pos + 16).ok_or("corrupt CD")?;
        let comp_sz = read_u32_le(data, pos + 20).ok_or("corrupt CD")?;
        let uncomp_sz = read_u32_le(data, pos + 24).ok_or("corrupt CD")?;
        let name_len = read_u16_le(data, pos + 28).ok_or("corrupt CD")? as usize;
        let extra_len = read_u16_le(data, pos + 30).ok_or("corrupt CD")? as usize;
        let comment_len = read_u16_le(data, pos + 32).ok_or("corrupt CD")? as usize;
        let local_off = read_u32_le(data, pos + 42).ok_or("corrupt CD")? as usize;
        let name_bytes = data
            .get(pos + 46..pos + 46 + name_len)
            .ok_or("corrupt CD filename")?;
        let filename = String::from_utf8_lossy(name_bytes).into_owned();
        pos += 46 + name_len + extra_len + comment_len;

        if data.get(local_off..local_off + 4) != Some(b"PK\x03\x04") {
            return Err("Bad magic number for local file header".to_owned());
        }
        let l_name_len = read_u16_le(data, local_off + 26).ok_or("corrupt LFH")? as usize;
        let l_extra_len = read_u16_le(data, local_off + 28).ok_or("corrupt LFH")? as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start + comp_sz as usize;
        let comp_bytes = data
            .get(data_start..data_end)
            .ok_or("truncated zip entry data")?
            .to_vec();

        entries.push(ZipEntry {
            filename,
            compress_type: method,
            crc,
            compress_size: comp_sz,
            file_size: uncomp_sz,
            compressed_data: comp_bytes,
        });
    }
    Ok(entries)
}

fn serialize_zip_bytes(entries: &[ZipEntry]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut offsets = Vec::with_capacity(entries.len());

    // Local file headers + data
    for ent in entries {
        offsets.push(out.len() as u32);
        let name_b = ent.filename.as_bytes();
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed 2.0
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 filename flag
        out.extend_from_slice(&ent.compress_type.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0x5421u16.to_le_bytes()); // mod date
        out.extend_from_slice(&ent.crc.to_le_bytes());
        out.extend_from_slice(&ent.compress_size.to_le_bytes());
        out.extend_from_slice(&ent.file_size.to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_b);
        out.extend_from_slice(&ent.compressed_data);
    }

    // Central directory
    let cd_start = out.len() as u32;
    for (ent, &loc_off) in entries.iter().zip(offsets.iter()) {
        let name_b = ent.filename.as_bytes();
        out.extend_from_slice(b"PK\x01\x02");
        out.extend_from_slice(&20u16.to_le_bytes()); // version made by
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8
        out.extend_from_slice(&ent.compress_type.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0x5421u16.to_le_bytes());
        out.extend_from_slice(&ent.crc.to_le_bytes());
        out.extend_from_slice(&ent.compress_size.to_le_bytes());
        out.extend_from_slice(&ent.file_size.to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0u16.to_le_bytes()); // disk number
        out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        out.extend_from_slice(&loc_off.to_le_bytes());
        out.extend_from_slice(name_b);
    }
    let cd_size = (out.len() as u32) - cd_start;

    // EOCD
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_start.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn decompress_zip_entry(ent: &ZipEntry) -> Result<Vec<u8>, String> {
    let raw = match i64::from(ent.compress_type) {
        ZIP_STORED => ent.compressed_data.clone(),
        ZIP_DEFLATED => zlib_decompress_wbits(&ent.compressed_data, -15)?,
        other => return Err(format!("Unsupported zip compression method {other}")),
    };
    let actual_crc = crc32_bytes(&raw, 0);
    if actual_crc != ent.crc {
        return Err(format!("Bad CRC-32 for file '{}'", ent.filename));
    }
    Ok(raw)
}

pub(crate) fn read_zip_file_map(
    path: &std::path::Path,
) -> Result<std::collections::HashMap<String, Vec<u8>>, String> {
    let data = std::fs::read(path).map_err(|e| format!("{e}"))?;
    let entries = parse_zip_bytes(&data)?;
    let mut map = std::collections::HashMap::with_capacity(entries.len());
    for ent in &entries {
        if ent.filename.ends_with('/') {
            continue;
        }
        let raw = decompress_zip_entry(ent)?;
        map.insert(ent.filename.clone(), raw);
    }
    Ok(map)
}

fn wrap_zip_info(ent: &ZipEntry) -> PyVal {
    make_native_obj(
        "ZipInfo",
        vec![
            ("filename".to_owned(), py_str_val(ent.filename.clone())),
            (
                "compress_type".to_owned(),
                py_int_val(i64::from(ent.compress_type)),
            ),
            ("CRC".to_owned(), py_int_val(i64::from(ent.crc))),
            (
                "compress_size".to_owned(),
                py_int_val(i64::from(ent.compress_size)),
            ),
            ("file_size".to_owned(), py_int_val(i64::from(ent.file_size))),
        ],
    )
}

fn read_fileobj_bytes(v: PyVal) -> Result<Vec<u8>, String> {
    let read_m = ops::py_getattr(v, "read");
    if ops::has_exc() {
        ops::clear_exc();
        return Err("file object has no read() method".to_owned());
    }
    let data = ops::call_value(read_m, &[], &[]);
    if ops::has_exc() {
        ops::clear_exc();
        return Err("failed to read from file object".to_owned());
    }
    as_bytes_exact(data).ok_or_else(|| "file object read() did not return bytes".to_owned())
}

fn write_fileobj_bytes(v: PyVal, bytes: &[u8]) -> Result<(), String> {
    let write_m = ops::py_getattr(v, "write");
    if ops::has_exc() {
        ops::clear_exc();
        return Err("file object has no write() method".to_owned());
    }
    let _ = ops::call_value(write_m, &[py_bytes_val(bytes.to_vec())], &[]);
    if ops::has_exc() {
        ops::clear_exc();
        return Err("failed to write to file object".to_owned());
    }
    Ok(())
}

pub(crate) fn build_zipfile_module() -> PyVal {
    let bad_zip = ensure_exc_subclass("BadZipFile", "Exception");

    let zipinfo_ctor = make_fn("ZipInfo", |args, _| {
        let filename = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        wrap_zip_info(&ZipEntry {
            filename,
            compress_type: ZIP_STORED as u16,
            crc: 0,
            compress_size: 0,
            file_size: 0,
            compressed_data: Vec::new(),
        })
    });

    let is_zipfile_fn = make_fn("is_zipfile", |args, _| {
        let Some(&arg) = args.first() else {
            return PyVal::FALSE;
        };
        let bytes = if let Some(p) = as_str_exact(arg) {
            std::fs::read(p).ok()
        } else {
            read_fileobj_bytes(arg).ok()
        };
        let ok = bytes.is_some_and(|b| parse_zip_bytes(&b).is_ok());
        PyVal::from_bool(ok)
    });

    let zipfile_ctor = make_fn("ZipFile", |args, kw| {
        let Some(&file_arg) = args.first() else {
            return raise_exc("TypeError", "ZipFile() missing required argument 'file'");
        };
        let mode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "mode"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "r".to_owned());
        let compression = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "compression"))
            .and_then(as_i64)
            .unwrap_or(ZIP_STORED) as u16;
        let compresslevel = kw_get(kw, "compresslevel").and_then(as_i64).unwrap_or(-1) as i32;

        enum Target {
            Path(String),
            FileObj(PyVal),
        }
        let target = if let Some(p) = as_str_exact(file_arg) {
            Target::Path(p)
        } else {
            // Also check pathlib.Path via `__fspath__` or `str()` if not a BytesIO.
            let fspath = ops::py_getattr(file_arg, "__fspath__");
            if !ops::has_exc() {
                let p = ops::call_value(fspath, &[], &[]);
                if !ops::has_exc()
                    && let Some(ps) = as_str_exact(p)
                {
                    Target::Path(ps)
                } else {
                    if ops::has_exc() {
                        ops::clear_exc();
                    }
                    Target::FileObj(file_arg)
                }
            } else {
                ops::clear_exc();
                Target::FileObj(file_arg)
            }
        };

        let is_write = mode.starts_with('w') || mode.starts_with('x') || mode.starts_with('a');
        let entries = if mode.starts_with('r') || mode.starts_with('a') {
            let raw = match &target {
                Target::Path(p) => match std::fs::read(p) {
                    Ok(b) => Some(b),
                    Err(e) if mode.starts_with('a') && e.kind() == std::io::ErrorKind::NotFound => {
                        None
                    }
                    Err(e) => return py_io_err(&e),
                },
                Target::FileObj(fo) => match read_fileobj_bytes(*fo) {
                    Ok(b) => Some(b),
                    Err(e) => return raise_exc("BadZipFile", e),
                },
            };
            match raw {
                Some(b) if !b.is_empty() => match parse_zip_bytes(&b) {
                    Ok(v) => v,
                    Err(e) => return raise_exc("BadZipFile", e),
                },
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };

        struct ZipState {
            target: Target,
            is_write: bool,
            compression: u16,
            compresslevel: i32,
            entries: Vec<ZipEntry>,
            dirty: bool,
            closed: bool,
        }

        let st = Arc::new(Mutex::new(ZipState {
            target,
            is_write,
            compression,
            compresslevel,
            entries,
            dirty: is_write,
            closed: false,
        }));
        let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

        let s = Arc::clone(&st);
        let namelist_fn = make_fn("namelist", move |_, _| {
            let names = s
                .lock()
                .ok()
                .map(|g| {
                    g.entries
                        .iter()
                        .map(|e| py_str_val(e.filename.clone()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            py_list_val(names)
        });

        let s = Arc::clone(&st);
        let infolist_fn = make_fn("infolist", move |_, _| {
            let infos = s
                .lock()
                .ok()
                .map(|g| g.entries.iter().map(wrap_zip_info).collect::<Vec<_>>())
                .unwrap_or_default();
            py_list_val(infos)
        });

        let s = Arc::clone(&st);
        let getinfo_fn = make_fn("getinfo", move |args, _| {
            let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let Ok(g) = s.lock() else {
                return raise_exc("RuntimeError", "ZipFile lock poisoned");
            };
            match g.entries.iter().find(|e| e.filename == name) {
                Some(ent) => wrap_zip_info(ent),
                None => raise_exc(
                    "KeyError",
                    format!("There is no item named '{name}' in the archive"),
                ),
            }
        });

        let s = Arc::clone(&st);
        let read_fn = make_fn("read", move |args, _| {
            let Some(&name_arg) = args.first() else {
                return raise_exc("TypeError", "read() missing argument 'name'");
            };
            let name = if let Some(s) = as_str_exact(name_arg) {
                s
            } else {
                let fn_attr = ops::py_getattr(name_arg, "filename");
                if ops::has_exc() {
                    ops::clear_exc();
                    fmt::py_str(name_arg)
                } else {
                    fmt::py_str(fn_attr)
                }
            };
            let Ok(g) = s.lock() else {
                return raise_exc("RuntimeError", "ZipFile lock poisoned");
            };
            let Some(ent) = g.entries.iter().find(|e| e.filename == name) else {
                return raise_exc(
                    "KeyError",
                    format!("There is no item named '{name}' in the archive"),
                );
            };
            match decompress_zip_entry(ent) {
                Ok(b) => py_bytes_val(b),
                Err(e) => raise_exc("BadZipFile", e),
            }
        });

        let s = Arc::clone(&st);
        let writestr_fn = make_fn("writestr", move |args, kw| {
            if args.len() < 2 {
                return raise_exc("TypeError", "writestr() requires zinfo_or_arcname and data");
            }
            let arcname = if let Some(s) = as_str_exact(args[0]) {
                s
            } else {
                let fn_attr = ops::py_getattr(args[0], "filename");
                if ops::has_exc() {
                    ops::clear_exc();
                    fmt::py_str(args[0])
                } else {
                    fmt::py_str(fn_attr)
                }
            };
            let raw = if let Some(b) = as_bytes_exact(args[1]) {
                b
            } else if let Some(txt) = as_str_exact(args[1]) {
                txt.into_bytes()
            } else {
                return raise_exc("TypeError", "writestr() data must be bytes or str");
            };
            let Ok(mut g) = s.lock() else {
                return raise_exc("RuntimeError", "ZipFile lock poisoned");
            };
            if !g.is_write {
                return raise_exc("OSError", "ZipFile not open for writing");
            }
            let method = args
                .get(2)
                .copied()
                .or_else(|| kw_get(kw, "compress_type"))
                .and_then(as_i64)
                .map_or(g.compression, |v| v as u16);
            let crc = crc32_bytes(&raw, 0);
            let comp_data = if i64::from(method) == ZIP_DEFLATED {
                match zlib_compress_wbits(&raw, g.compresslevel, -15) {
                    Ok(c) => c,
                    Err(e) => return raise_exc("OSError", e),
                }
            } else {
                raw.clone()
            };
            g.entries.push(ZipEntry {
                filename: arcname,
                compress_type: method,
                crc,
                compress_size: comp_data.len() as u32,
                file_size: raw.len() as u32,
                compressed_data: comp_data,
            });
            g.dirty = true;
            PyVal::NONE
        });

        let s = Arc::clone(&st);
        let write_fn = make_fn("write", move |args, kw| {
            let Some(&fname_v) = args.first() else {
                return raise_exc("TypeError", "write() missing required argument 'filename'");
            };
            let fpath = fmt::py_str(fname_v);
            let arcname = args
                .get(1)
                .copied()
                .or_else(|| kw_get(kw, "arcname"))
                .filter(|v| !v.is_none())
                .map(fmt::py_str)
                .unwrap_or_else(|| fpath.trim_start_matches('/').to_owned());
            let raw = match std::fs::read(&fpath) {
                Ok(b) => b,
                Err(e) => return py_io_err(&e),
            };
            let Ok(mut g) = s.lock() else {
                return raise_exc("RuntimeError", "ZipFile lock poisoned");
            };
            let method = args
                .get(2)
                .copied()
                .or_else(|| kw_get(kw, "compress_type"))
                .and_then(as_i64)
                .map_or(g.compression, |v| v as u16);
            let crc = crc32_bytes(&raw, 0);
            let comp_data = if i64::from(method) == ZIP_DEFLATED {
                match zlib_compress_wbits(&raw, g.compresslevel, -15) {
                    Ok(c) => c,
                    Err(e) => return raise_exc("OSError", e),
                }
            } else {
                raw.clone()
            };
            g.entries.push(ZipEntry {
                filename: arcname,
                compress_type: method,
                crc,
                compress_size: comp_data.len() as u32,
                file_size: raw.len() as u32,
                compressed_data: comp_data,
            });
            g.dirty = true;
            PyVal::NONE
        });

        let s = Arc::clone(&st);
        let extractall_fn = make_fn("extractall", move |args, kw| {
            let dest = args
                .first()
                .copied()
                .or_else(|| kw_get(kw, "path"))
                .filter(|v| !v.is_none())
                .map(fmt::py_str)
                .unwrap_or_else(|| ".".to_owned());
            let Ok(g) = s.lock() else {
                return raise_exc("RuntimeError", "ZipFile lock poisoned");
            };
            for ent in &g.entries {
                let rel = ent.filename.trim_start_matches('/');
                let out_path = Path::new(&dest).join(rel);
                if ent.filename.ends_with('/') {
                    let _ = std::fs::create_dir_all(&out_path);
                    continue;
                }
                if let Some(parent) = out_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                match decompress_zip_entry(ent) {
                    Ok(raw) => {
                        if let Err(e) = std::fs::write(&out_path, raw) {
                            return py_io_err(&e);
                        }
                    }
                    Err(e) => return raise_exc("BadZipFile", e),
                }
            }
            PyVal::NONE
        });

        let flush_zip = |st_arc: &Arc<Mutex<ZipState>>| -> Result<(), String> {
            let Ok(mut g) = st_arc.lock() else {
                return Ok(());
            };
            if g.closed {
                return Ok(());
            }
            g.closed = true;
            if g.is_write && g.dirty {
                let bytes = serialize_zip_bytes(&g.entries);
                match &g.target {
                    Target::Path(p) => std::fs::write(p, bytes).map_err(|e| e.to_string())?,
                    Target::FileObj(fo) => write_fileobj_bytes(*fo, &bytes)?,
                }
            }
            Ok(())
        };

        let s = Arc::clone(&st);
        let close_fn = make_fn("close", move |_, _| {
            if let Err(e) = flush_zip(&s) {
                return raise_exc("OSError", e);
            }
            PyVal::NONE
        });

        let sr = Arc::clone(&self_ref);
        let enter_fn = make_fn("__enter__", move |_, _| {
            sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
        });

        let s = Arc::clone(&st);
        let exit_fn = make_fn("__exit__", move |_, _| {
            let _ = flush_zip(&s);
            PyVal::FALSE
        });

        let obj = make_native_obj(
            "ZipFile",
            vec![
                ("namelist".to_owned(), namelist_fn),
                ("infolist".to_owned(), infolist_fn),
                ("getinfo".to_owned(), getinfo_fn),
                ("read".to_owned(), read_fn),
                ("write".to_owned(), write_fn),
                ("writestr".to_owned(), writestr_fn),
                ("extractall".to_owned(), extractall_fn),
                ("close".to_owned(), close_fn),
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
            ],
        );
        if let Ok(mut g) = self_ref.lock() {
            *g = Some(obj);
        }
        obj
    });

    make_module(
        "zipfile",
        vec![
            ("ZipFile".to_owned(), zipfile_ctor),
            ("ZipInfo".to_owned(), zipinfo_ctor),
            ("is_zipfile".to_owned(), is_zipfile_fn),
            ("BadZipFile".to_owned(), bad_zip),
            ("ZIP_STORED".to_owned(), py_int_val(ZIP_STORED)),
            ("ZIP_DEFLATED".to_owned(), py_int_val(ZIP_DEFLATED)),
        ],
    )
}

// =========================================================================
// Pure-Safe `tarfile` (POSIX ustar + PAX + gz/bz2/xz Compression)
// =========================================================================

#[derive(Clone)]
struct TarEntry {
    name: String,
    size: usize,
    mode: u32,
    typeflag: u8,
    data: Vec<u8>,
}

struct TarInfoHandle(Arc<Mutex<TarEntry>>);

fn parse_octal_field(slice: &[u8]) -> usize {
    let s = String::from_utf8_lossy(slice);
    let trimmed = s.trim_matches(|c: char| c == '\0' || c == ' ');
    usize::from_str_radix(trimmed, 8).unwrap_or(0)
}

fn parse_cstr_field(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

fn parse_tar_bytes(raw: &[u8]) -> Result<Vec<TarEntry>, String> {
    let mut entries = Vec::new();
    let mut pos = 0usize;
    let mut pax_path_override: Option<String> = None;

    while pos + 512 <= raw.len() {
        let hdr = &raw[pos..pos + 512];
        pos += 512;
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        let name_part = parse_cstr_field(&hdr[0..100]);
        let mode = parse_octal_field(&hdr[100..108]) as u32;
        let size = parse_octal_field(&hdr[124..136]);
        let typeflag = hdr[156];
        let prefix = parse_cstr_field(&hdr[345..500]);

        let data_end = pos + size;
        if data_end > raw.len() {
            return Err("unexpected end of tar archive".to_owned());
        }
        let payload = raw[pos..data_end].to_vec();
        let pad = (512 - (size % 512)) % 512;
        pos += size + pad;

        if typeflag == b'x' || typeflag == b'g' {
            // PAX extended header: parse `<len> key=value\n` records for `path=`.
            let pax_str = String::from_utf8_lossy(&payload);
            for line in pax_str.lines() {
                if let Some((_, kv)) = line.split_once(' ')
                    && let Some(p) = kv.strip_prefix("path=")
                {
                    pax_path_override = Some(p.to_owned());
                }
            }
            continue;
        }
        if typeflag == b'L' {
            // GNU LongLink path override
            pax_path_override = Some(parse_cstr_field(&payload));
            continue;
        }

        let full_name = if let Some(ov) = pax_path_override.take() {
            ov
        } else if !prefix.is_empty() {
            format!("{prefix}/{name_part}")
        } else {
            name_part
        };

        entries.push(TarEntry {
            name: full_name,
            size,
            mode: if mode == 0 { 0o644 } else { mode },
            typeflag: if typeflag == 0 { b'0' } else { typeflag },
            data: payload,
        });
    }
    Ok(entries)
}

fn serialize_tar_bytes(entries: &[TarEntry]) -> Vec<u8> {
    let mut out = Vec::new();
    for ent in entries {
        let mut hdr = [0u8; 512];
        let nb = ent.name.as_bytes();
        let nlen = nb.len().min(100);
        hdr[0..nlen].copy_from_slice(&nb[..nlen]);
        let _ = write!(&mut hdr[100..108], "{:07o}\0", ent.mode & 0o7777);
        let _ = write!(&mut hdr[108..116], "{:07o}\0", 0);
        let _ = write!(&mut hdr[116..124], "{:07o}\0", 0);
        let _ = write!(&mut hdr[124..136], "{:011o}\0", ent.data.len());
        let _ = write!(&mut hdr[136..148], "{:011o}\0", 0);
        // Checksum field initially spaces
        hdr[148..156].fill(b' ');
        hdr[156] = ent.typeflag;
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let chksum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
        let _ = write!(&mut hdr[148..156], "{chksum:06o}\0 ");

        out.extend_from_slice(&hdr);
        out.extend_from_slice(&ent.data);
        let pad = (512 - (ent.data.len() % 512)) % 512;
        out.resize(out.len() + pad, 0);
    }
    // Two 512-byte zero blocks mark EOF.
    out.resize(out.len() + 1024, 0);
    out
}

fn detect_tar_codec(mode: &str, data: Option<&[u8]>) -> Option<CodecKind> {
    if mode.ends_with(":gz") {
        return Some(CodecKind::Gzip);
    }
    if mode.ends_with(":bz2") {
        return Some(CodecKind::Bz2);
    }
    if mode.ends_with(":xz") {
        return Some(CodecKind::Lzma);
    }
    if let Some(b) = data {
        if b.starts_with(&[0x1f, 0x8b]) {
            return Some(CodecKind::Gzip);
        }
        if b.starts_with(b"BZh") {
            return Some(CodecKind::Bz2);
        }
        if b.starts_with(&[0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00]) {
            return Some(CodecKind::Lzma);
        }
    }
    None
}

fn wrap_tar_info(ent: TarEntry) -> PyVal {
    let st = Arc::new(Mutex::new(ent));

    let s = Arc::clone(&st);
    let isfile_fn = make_fn("isfile", move |_, _| {
        let b = s
            .lock()
            .ok()
            .is_some_and(|g| g.typeflag == b'0' || g.typeflag == 0);
        PyVal::from_bool(b)
    });
    let s = Arc::clone(&st);
    let isdir_fn = make_fn("isdir", move |_, _| {
        let b = s.lock().ok().is_some_and(|g| g.typeflag == b'5');
        PyVal::from_bool(b)
    });
    let s = Arc::clone(&st);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let k = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        let Ok(g) = s.lock() else {
            return raise_exc("RuntimeError", "TarInfo lock poisoned");
        };
        match k.as_str() {
            "name" => py_str_val(g.name.clone()),
            "size" => py_int_val(g.size as i64),
            "mode" => py_int_val(i64::from(g.mode)),
            "type" => py_bytes_val(vec![g.typeflag]),
            _ => raise_exc(
                "AttributeError",
                format!("'TarInfo' object has no attribute '{k}'"),
            ),
        }
    });
    let s = Arc::clone(&st);
    let setattr_fn = make_fn("__setattr__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let k = as_str_exact(args[0]).unwrap_or_default();
        if let Ok(mut g) = s.lock() {
            match k.as_str() {
                "name" => g.name = fmt::py_str(args[1]),
                "size" => {
                    if let Some(n) = as_i64(args[1]) {
                        g.size = n.max(0) as usize;
                    }
                }
                "mode" => {
                    if let Some(n) = as_i64(args[1]) {
                        g.mode = n as u32;
                    }
                }
                _ => {}
            }
        }
        PyVal::NONE
    });

    make_native_obj_with(
        "TarInfo",
        vec![
            ("isfile".to_owned(), isfile_fn),
            ("isdir".to_owned(), isdir_fn),
            ("__getattr__".to_owned(), getattr_fn),
            ("__setattr__".to_owned(), setattr_fn),
        ],
        TarInfoHandle(st),
    )
}

pub(crate) fn build_tarfile_module() -> PyVal {
    let tar_err = ensure_exc_subclass("TarError", "Exception");
    let read_err = ensure_exc_subclass("ReadError", "TarError");

    let tarinfo_ctor = make_fn("TarInfo", |args, _| {
        let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        wrap_tar_info(TarEntry {
            name,
            size: 0,
            mode: 0o644,
            typeflag: b'0',
            data: Vec::new(),
        })
    });

    let open_fn = make_fn("open", |args, kw| {
        let name_v = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "name"))
            .filter(|v| !v.is_none());
        let mode = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "mode"))
            .and_then(as_str_exact)
            .unwrap_or_else(|| "r".to_owned());
        let fileobj_v = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "fileobj"))
            .filter(|v| !v.is_none());

        let is_write = mode.starts_with('w') || mode.starts_with('x');
        let path_opt = name_v.map(fmt::py_str);

        let entries = if !is_write {
            let raw = if let Some(fo) = fileobj_v {
                match read_fileobj_bytes(fo) {
                    Ok(b) => b,
                    Err(e) => return raise_exc("ReadError", e),
                }
            } else if let Some(ref p) = path_opt {
                match std::fs::read(p) {
                    Ok(b) => b,
                    Err(e) => return py_io_err(&e),
                }
            } else {
                return raise_exc("ValueError", "nothing to open");
            };
            let unpacked = if let Some(codec) = detect_tar_codec(&mode, Some(&raw)) {
                match codec_decompress(codec, &raw) {
                    Ok(b) => b,
                    Err(e) => return raise_exc("ReadError", e),
                }
            } else {
                raw
            };
            match parse_tar_bytes(&unpacked) {
                Ok(v) => v,
                Err(e) => return raise_exc("ReadError", e),
            }
        } else {
            Vec::new()
        };

        struct TarState {
            path_opt: Option<String>,
            fileobj_opt: Option<PyVal>,
            mode: String,
            is_write: bool,
            entries: Vec<TarEntry>,
            closed: bool,
        }

        let st = Arc::new(Mutex::new(TarState {
            path_opt,
            fileobj_opt: fileobj_v,
            mode,
            is_write,
            entries,
            closed: false,
        }));
        let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

        let s = Arc::clone(&st);
        let getnames_fn = make_fn("getnames", move |_, _| {
            let names = s
                .lock()
                .ok()
                .map(|g| {
                    g.entries
                        .iter()
                        .map(|e| py_str_val(e.name.clone()))
                        .collect()
                })
                .unwrap_or_default();
            py_list_val(names)
        });

        let s = Arc::clone(&st);
        let getmembers_fn = make_fn("getmembers", move |_, _| {
            let mems = s
                .lock()
                .ok()
                .map(|g| {
                    g.entries
                        .iter()
                        .cloned()
                        .map(wrap_tar_info)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            py_list_val(mems)
        });

        let s = Arc::clone(&st);
        let getmember_fn = make_fn("getmember", move |args, _| {
            let name = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
            let Ok(g) = s.lock() else {
                return raise_exc("RuntimeError", "TarFile lock poisoned");
            };
            match g.entries.iter().find(|e| e.name == name) {
                Some(e) => wrap_tar_info(e.clone()),
                None => raise_exc("KeyError", format!("filename '{name}' not found")),
            }
        });

        let s = Arc::clone(&st);
        let extractfile_fn = make_fn("extractfile", move |args, _| {
            let Some(&arg) = args.first() else {
                return PyVal::NONE;
            };
            let name = if let Some(th) = extract_payload::<TarInfoHandle>(arg) {
                th.0.lock().ok().map(|g| g.name.clone()).unwrap_or_default()
            } else {
                fmt::py_str(arg)
            };
            let Ok(g) = s.lock() else {
                return PyVal::NONE;
            };
            let Some(ent) = g.entries.iter().find(|e| e.name == name) else {
                return raise_exc("KeyError", format!("filename '{name}' not found"));
            };
            if ent.typeflag == b'5' {
                return PyVal::NONE;
            }
            let payload = Arc::new(ent.data.clone());
            let p1 = Arc::clone(&payload);
            let read_m = make_fn("read", move |_, _| py_bytes_val((*p1).clone()));
            let enter_m = make_fn("__enter__", move |_, _| PyVal::NONE);
            let exit_m = make_fn("__exit__", |_, _| PyVal::FALSE);
            let holder: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));
            let h = Arc::clone(&holder);
            let enter_self = make_fn("__enter__", move |_, _| {
                h.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
            });
            let _ = enter_m;
            let obj = make_native_obj(
                "ExFileObject",
                vec![
                    ("read".to_owned(), read_m),
                    ("close".to_owned(), make_fn("close", |_, _| PyVal::NONE)),
                    ("__enter__".to_owned(), enter_self),
                    ("__exit__".to_owned(), exit_m),
                ],
            );
            if let Ok(mut hg) = holder.lock() {
                *hg = Some(obj);
            }
            obj
        });

        let s = Arc::clone(&st);
        let add_fn = make_fn("add", move |args, kw| {
            let Some(&p_v) = args.first() else {
                return raise_exc("TypeError", "add() missing name");
            };
            let fpath = fmt::py_str(p_v);
            let arcname = args
                .get(1)
                .copied()
                .or_else(|| kw_get(kw, "arcname"))
                .filter(|v| !v.is_none())
                .map(fmt::py_str)
                .unwrap_or_else(|| fpath.trim_start_matches('/').to_owned());
            let data = match std::fs::read(&fpath) {
                Ok(b) => b,
                Err(e) => return py_io_err(&e),
            };
            if let Ok(mut g) = s.lock() {
                g.entries.push(TarEntry {
                    name: arcname,
                    size: data.len(),
                    mode: 0o644,
                    typeflag: b'0',
                    data,
                });
            }
            PyVal::NONE
        });

        let s = Arc::clone(&st);
        let addfile_fn = make_fn("addfile", move |args, _| {
            let Some(&ti_v) = args.first() else {
                return raise_exc("TypeError", "addfile() missing tarinfo");
            };
            let Some(th) = extract_payload::<TarInfoHandle>(ti_v) else {
                return raise_exc("TypeError", "addfile() argument 1 must be TarInfo");
            };
            let mut ent = match th.0.lock() {
                Ok(g) => g.clone(),
                Err(_) => return raise_exc("RuntimeError", "TarInfo lock poisoned"),
            };
            if let Some(&fo) = args.get(1)
                && !fo.is_none()
            {
                match read_fileobj_bytes(fo) {
                    Ok(b) => {
                        ent.size = b.len();
                        ent.data = b;
                    }
                    Err(e) => return raise_exc("OSError", e),
                }
            }
            if let Ok(mut g) = s.lock() {
                g.entries.push(ent);
            }
            PyVal::NONE
        });

        let s = Arc::clone(&st);
        let extractall_fn = make_fn("extractall", move |args, kw| {
            let dest = args
                .first()
                .copied()
                .or_else(|| kw_get(kw, "path"))
                .filter(|v| !v.is_none())
                .map(fmt::py_str)
                .unwrap_or_else(|| ".".to_owned());
            let Ok(g) = s.lock() else {
                return raise_exc("RuntimeError", "TarFile lock poisoned");
            };
            for ent in &g.entries {
                let rel = ent.name.trim_start_matches('/');
                let out_path = Path::new(&dest).join(rel);
                if ent.typeflag == b'5' {
                    let _ = std::fs::create_dir_all(&out_path);
                    continue;
                }
                if let Some(parent) = out_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if let Err(e) = std::fs::write(&out_path, &ent.data) {
                    return py_io_err(&e);
                }
            }
            PyVal::NONE
        });

        let flush_tar = |st_arc: &Arc<Mutex<TarState>>| -> Result<(), String> {
            let Ok(mut g) = st_arc.lock() else {
                return Ok(());
            };
            if g.closed {
                return Ok(());
            }
            g.closed = true;
            if g.is_write {
                let raw_tar = serialize_tar_bytes(&g.entries);
                let out_bytes = if let Some(codec) = detect_tar_codec(&g.mode, None) {
                    codec_compress(codec, &raw_tar, 6)?
                } else {
                    raw_tar
                };
                if let Some(fo) = g.fileobj_opt {
                    write_fileobj_bytes(fo, &out_bytes)?;
                } else if let Some(ref p) = g.path_opt {
                    std::fs::write(p, out_bytes).map_err(|e| e.to_string())?;
                }
            }
            Ok(())
        };

        let s = Arc::clone(&st);
        let close_fn = make_fn("close", move |_, _| {
            if let Err(e) = flush_tar(&s) {
                return raise_exc("OSError", e);
            }
            PyVal::NONE
        });

        let sr = Arc::clone(&self_ref);
        let enter_fn = make_fn("__enter__", move |_, _| {
            sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
        });

        let s = Arc::clone(&st);
        let exit_fn = make_fn("__exit__", move |_, _| {
            let _ = flush_tar(&s);
            PyVal::FALSE
        });

        let obj = make_native_obj(
            "TarFile",
            vec![
                ("getnames".to_owned(), getnames_fn),
                ("getmembers".to_owned(), getmembers_fn),
                ("getmember".to_owned(), getmember_fn),
                ("extractfile".to_owned(), extractfile_fn),
                ("add".to_owned(), add_fn),
                ("addfile".to_owned(), addfile_fn),
                ("extractall".to_owned(), extractall_fn),
                ("close".to_owned(), close_fn),
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
            ],
        );
        if let Ok(mut g) = self_ref.lock() {
            *g = Some(obj);
        }
        obj
    });

    make_module(
        "tarfile",
        vec![
            ("open".to_owned(), open_fn),
            ("TarFile".to_owned(), open_fn),
            ("TarInfo".to_owned(), tarinfo_ctor),
            ("TarError".to_owned(), tar_err),
            ("ReadError".to_owned(), read_err),
            ("REGTYPE".to_owned(), py_bytes_val(vec![b'0'])),
            ("DIRTYPE".to_owned(), py_bytes_val(vec![b'5'])),
            ("SYMTYPE".to_owned(), py_bytes_val(vec![b'2'])),
        ],
    )
}
