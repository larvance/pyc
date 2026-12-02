//! Isolated dynamic FFI shim for `zlib` via `dlopen("libz.so.1")` (zero extra static link flags).
//!
//! Exports both the Python `zlib` module and internal `wbits`-parameterized deflate/inflate &
//! CRC-32 helpers shared by `gzip` (`wbits = 31`) and `zipfile` (`wbits = -15`).

#![allow(unsafe_code)]

use std::ffi::{CStr, c_char, c_int, c_uint, c_ulong, c_void};
use std::sync::OnceLock;

use pyc_rt::val::PyVal;

use crate::{
    as_bytes_exact, as_i64, ensure_exc_subclass, kw_get, make_fn, make_module, py_bytes_val,
    py_int_val, raise_exc,
};

const RTLD_LAZY: c_int = 1;
const Z_OK: c_int = 0;
const Z_STREAM_END: c_int = 1;
const Z_BUF_ERROR: c_int = -5;
const Z_NO_FLUSH: c_int = 0;
const Z_FINISH: c_int = 4;
const Z_DEFLATED: c_int = 8;
const Z_DEFAULT_STRATEGY: c_int = 0;

#[repr(C)]
struct ZStream {
    next_in: *const u8,
    avail_in: c_uint,
    total_in: c_ulong,
    next_out: *mut u8,
    avail_out: c_uint,
    total_out: c_ulong,
    msg: *const c_char,
    state: *mut c_void,
    zalloc: *mut c_void,
    zfree: *mut c_void,
    opaque: *mut c_void,
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

impl ZStream {
    fn zeroed() -> Self {
        Self {
            next_in: std::ptr::null(),
            avail_in: 0,
            total_in: 0,
            next_out: std::ptr::null_mut(),
            avail_out: 0,
            total_out: 0,
            msg: std::ptr::null(),
            state: std::ptr::null_mut(),
            zalloc: std::ptr::null_mut(),
            zfree: std::ptr::null_mut(),
            opaque: std::ptr::null_mut(),
            data_type: 0,
            adler: 0,
            reserved: 0,
        }
    }
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type ZlibVersionFn = unsafe extern "C" fn() -> *const c_char;
type DeflateInit2Fn = unsafe extern "C" fn(
    *mut ZStream,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_char,
    c_int,
) -> c_int;
type DeflateFn = unsafe extern "C" fn(*mut ZStream, c_int) -> c_int;
type DeflateEndFn = unsafe extern "C" fn(*mut ZStream) -> c_int;
type InflateInit2Fn = unsafe extern "C" fn(*mut ZStream, c_int, *const c_char, c_int) -> c_int;
type InflateFn = unsafe extern "C" fn(*mut ZStream, c_int) -> c_int;
type InflateEndFn = unsafe extern "C" fn(*mut ZStream) -> c_int;
type Crc32Fn = unsafe extern "C" fn(c_ulong, *const u8, u32) -> c_ulong;
type Adler32Fn = unsafe extern "C" fn(c_ulong, *const u8, u32) -> c_ulong;

struct ZlibApi {
    version: ZlibVersionFn,
    deflate_init2: DeflateInit2Fn,
    deflate: DeflateFn,
    deflate_end: DeflateEndFn,
    inflate_init2: InflateInit2Fn,
    inflate: InflateFn,
    inflate_end: InflateEndFn,
    crc32: Crc32Fn,
    adler32: Adler32Fn,
}

// Function pointers loaded once from `libz.so.1` are immutable and thread-safe.
unsafe impl Send for ZlibApi {}
unsafe impl Sync for ZlibApi {}

static ZLIB: OnceLock<Option<ZlibApi>> = OnceLock::new();

fn load_zlib() -> Option<&'static ZlibApi> {
    ZLIB.get_or_init(|| unsafe {
        let mut handle = dlopen(c"libz.so.1".as_ptr(), RTLD_LAZY);
        if handle.is_null() {
            handle = dlopen(c"libz.so".as_ptr(), RTLD_LAZY);
        }
        if handle.is_null() {
            return None;
        }
        let sym = |name: &CStr| -> Option<*mut c_void> {
            let p = dlsym(handle, name.as_ptr());
            if p.is_null() { None } else { Some(p) }
        };
        let version = std::mem::transmute::<*mut c_void, ZlibVersionFn>(sym(c"zlibVersion")?);
        let deflate_init2 =
            std::mem::transmute::<*mut c_void, DeflateInit2Fn>(sym(c"deflateInit2_")?);
        let deflate = std::mem::transmute::<*mut c_void, DeflateFn>(sym(c"deflate")?);
        let deflate_end = std::mem::transmute::<*mut c_void, DeflateEndFn>(sym(c"deflateEnd")?);
        let inflate_init2 =
            std::mem::transmute::<*mut c_void, InflateInit2Fn>(sym(c"inflateInit2_")?);
        let inflate = std::mem::transmute::<*mut c_void, InflateFn>(sym(c"inflate")?);
        let inflate_end = std::mem::transmute::<*mut c_void, InflateEndFn>(sym(c"inflateEnd")?);
        let crc32 = std::mem::transmute::<*mut c_void, Crc32Fn>(sym(c"crc32")?);
        let adler32 = std::mem::transmute::<*mut c_void, Adler32Fn>(sym(c"adler32")?);
        Some(ZlibApi {
            version,
            deflate_init2,
            deflate,
            deflate_end,
            inflate_init2,
            inflate,
            inflate_end,
            crc32,
            adler32,
        })
    })
    .as_ref()
}

/// Computes IEEE 802.3 CRC-32 checksum using `libz.so.1` (falls back to pure-Rust table if absent).
pub(crate) fn crc32_bytes(data: &[u8], init: u32) -> u32 {
    if let Some(api) = load_zlib() {
        let mut crc = c_ulong::from(init);
        for chunk in data.chunks(u32::MAX as usize / 2) {
            // SAFETY: valid slice pointer and length passed to libz `crc32`.
            crc = unsafe { (api.crc32)(crc, chunk.as_ptr(), chunk.len() as u32) };
        }
        return crc as u32;
    }
    let mut crc = !init;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Compresses `data` with `libz.so.1` using the given `level` (`-1`..`9`) and `wbits`
/// (`15` = zlib, `-15` = raw deflate for `zipfile`, `31` = gzip).
pub(crate) fn zlib_compress_wbits(data: &[u8], level: i32, wbits: i32) -> Result<Vec<u8>, String> {
    let Some(api) = load_zlib() else {
        return Err("libz.so.1 not available".to_owned());
    };
    unsafe {
        let mut strm = ZStream::zeroed();
        let ver = (api.version)();
        let rc = (api.deflate_init2)(
            &mut strm,
            level as c_int,
            Z_DEFLATED,
            wbits as c_int,
            8,
            Z_DEFAULT_STRATEGY,
            ver,
            std::mem::size_of::<ZStream>() as c_int,
        );
        if rc != Z_OK {
            return Err(format!("zlib deflateInit2 error {rc}"));
        }
        strm.next_in = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        strm.avail_in = data.len() as c_uint;

        let mut out = Vec::with_capacity(data.len().saturating_add(64));
        let mut chunk = [0u8; 16_384];
        loop {
            strm.next_out = chunk.as_mut_ptr();
            strm.avail_out = chunk.len() as c_uint;
            let rc = (api.deflate)(&mut strm, Z_FINISH);
            let produced = chunk.len() - (strm.avail_out as usize);
            out.extend_from_slice(&chunk[..produced]);
            if rc == Z_STREAM_END {
                let _ = (api.deflate_end)(&mut strm);
                return Ok(out);
            }
            if rc != Z_OK && rc != Z_BUF_ERROR {
                let _ = (api.deflate_end)(&mut strm);
                return Err(format!("zlib deflate error {rc}"));
            }
        }
    }
}

/// Decompresses `data` with `libz.so.1` using the given `wbits`
/// (`15` = zlib, `-15` = raw deflate for `zipfile`, `31` = gzip, `47` = auto zlib/gzip).
pub(crate) fn zlib_decompress_wbits(data: &[u8], wbits: i32) -> Result<Vec<u8>, String> {
    let Some(api) = load_zlib() else {
        return Err("libz.so.1 not available".to_owned());
    };
    unsafe {
        let mut strm = ZStream::zeroed();
        let ver = (api.version)();
        let rc = (api.inflate_init2)(
            &mut strm,
            wbits as c_int,
            ver,
            std::mem::size_of::<ZStream>() as c_int,
        );
        if rc != Z_OK {
            return Err(format!("zlib inflateInit2 error {rc}"));
        }
        strm.next_in = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        strm.avail_in = data.len() as c_uint;

        let mut out = Vec::with_capacity(data.len().saturating_mul(2).max(256));
        let mut chunk = [0u8; 16_384];
        loop {
            strm.next_out = chunk.as_mut_ptr();
            strm.avail_out = chunk.len() as c_uint;
            let rc = (api.inflate)(&mut strm, Z_NO_FLUSH);
            let produced = chunk.len() - (strm.avail_out as usize);
            out.extend_from_slice(&chunk[..produced]);
            if rc == Z_STREAM_END {
                let _ = (api.inflate_end)(&mut strm);
                return Ok(out);
            }
            if rc != Z_OK {
                let _ = (api.inflate_end)(&mut strm);
                return Err(format!("zlib inflate error {rc}"));
            }
        }
    }
}

pub(crate) fn build_zlib_module() -> PyVal {
    let err_cls = ensure_exc_subclass("error", "Exception");

    let compress_fn = make_fn("compress", |args, kw| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let level = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "level"))
            .and_then(as_i64)
            .unwrap_or(-1) as i32;
        let wbits = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "wbits"))
            .and_then(as_i64)
            .unwrap_or(15) as i32;
        match zlib_compress_wbits(&data, level, wbits) {
            Ok(out) => py_bytes_val(out),
            Err(msg) => raise_exc("error", msg),
        }
    });

    let decompress_fn = make_fn("decompress", |args, kw| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let wbits = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "wbits"))
            .and_then(as_i64)
            .unwrap_or(15) as i32;
        match zlib_decompress_wbits(&data, wbits) {
            Ok(out) => py_bytes_val(out),
            Err(msg) => raise_exc("error", msg),
        }
    });

    let crc32_fn = make_fn("crc32", |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let init = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(0) as u32;
        py_int_val(i64::from(crc32_bytes(&data, init)))
    });

    let adler32_fn = make_fn("adler32", |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let init = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(1) as c_ulong;
        let Some(api) = load_zlib() else {
            return raise_exc("RuntimeError", "libz.so.1 not available");
        };
        unsafe {
            let res = (api.adler32)(init, data.as_ptr(), data.len() as u32);
            py_int_val((res & 0xffff_ffff) as i64)
        }
    });

    make_module(
        "zlib",
        vec![
            ("compress".to_owned(), compress_fn),
            ("decompress".to_owned(), decompress_fn),
            ("crc32".to_owned(), crc32_fn),
            ("adler32".to_owned(), adler32_fn),
            ("error".to_owned(), err_cls),
            ("MAX_WBITS".to_owned(), py_int_val(15)),
            ("DEFLATED".to_owned(), py_int_val(8)),
            ("Z_DEFAULT_COMPRESSION".to_owned(), py_int_val(-1)),
            ("Z_BEST_SPEED".to_owned(), py_int_val(1)),
            ("Z_BEST_COMPRESSION".to_owned(), py_int_val(9)),
        ],
    )
}
