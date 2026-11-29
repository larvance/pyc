//! Isolated dynamic FFI shim for `zlib` via `dlopen("libz.so.1")` (zero extra static link flags).

#![allow(unsafe_code)]

use std::ffi::{CStr, c_char, c_int, c_ulong, c_void};
use std::sync::OnceLock;

use pyc_rt::val::PyVal;

use crate::{as_bytes_exact, as_i64, make_fn, make_module, py_bytes_val, py_int_val, raise_exc};

const RTLD_LAZY: c_int = 1;
const Z_OK: c_int = 0;
const Z_BUF_ERROR: c_int = -5;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type Compress2Fn = unsafe extern "C" fn(*mut u8, *mut c_ulong, *const u8, c_ulong, c_int) -> c_int;
type CompressBoundFn = unsafe extern "C" fn(c_ulong) -> c_ulong;
type UncompressFn = unsafe extern "C" fn(*mut u8, *mut c_ulong, *const u8, c_ulong) -> c_int;
type Crc32Fn = unsafe extern "C" fn(c_ulong, *const u8, u32) -> c_ulong;
type Adler32Fn = unsafe extern "C" fn(c_ulong, *const u8, u32) -> c_ulong;

struct ZlibApi {
    compress2: Compress2Fn,
    compress_bound: CompressBoundFn,
    uncompress: UncompressFn,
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
        let compress2 = std::mem::transmute::<*mut c_void, Compress2Fn>(sym(c"compress2")?);
        let compress_bound =
            std::mem::transmute::<*mut c_void, CompressBoundFn>(sym(c"compressBound")?);
        let uncompress = std::mem::transmute::<*mut c_void, UncompressFn>(sym(c"uncompress")?);
        let crc32 = std::mem::transmute::<*mut c_void, Crc32Fn>(sym(c"crc32")?);
        let adler32 = std::mem::transmute::<*mut c_void, Adler32Fn>(sym(c"adler32")?);
        Some(ZlibApi {
            compress2,
            compress_bound,
            uncompress,
            crc32,
            adler32,
        })
    })
    .as_ref()
}

pub(crate) fn build_zlib_module() -> PyVal {
    let compress_fn = make_fn("compress", |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let level = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(-1) as c_int;
        let Some(api) = load_zlib() else {
            return raise_exc("RuntimeError", "libz.so.1 not available");
        };
        unsafe {
            let bound = (api.compress_bound)(data.len() as c_ulong) as usize;
            let mut out = vec![0u8; bound.max(64)];
            let mut dest_len = out.len() as c_ulong;
            let rc = (api.compress2)(
                out.as_mut_ptr(),
                &mut dest_len,
                data.as_ptr(),
                data.len() as c_ulong,
                level,
            );
            if rc != Z_OK {
                return raise_exc("ValueError", format!("zlib compress error {rc}"));
            }
            out.truncate(dest_len as usize);
            py_bytes_val(out)
        }
    });

    let decompress_fn = make_fn("decompress", |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let Some(api) = load_zlib() else {
            return raise_exc("RuntimeError", "libz.so.1 not available");
        };
        unsafe {
            let mut cap = (data.len() * 4).max(256);
            loop {
                let mut out = vec![0u8; cap];
                let mut dest_len = out.len() as c_ulong;
                let rc = (api.uncompress)(
                    out.as_mut_ptr(),
                    &mut dest_len,
                    data.as_ptr(),
                    data.len() as c_ulong,
                );
                if rc == Z_OK {
                    out.truncate(dest_len as usize);
                    return py_bytes_val(out);
                }
                if rc == Z_BUF_ERROR && cap < 256 * 1024 * 1024 {
                    cap *= 2;
                    continue;
                }
                return raise_exc("ValueError", format!("zlib decompress error {rc}"));
            }
        }
    });

    let crc32_fn = make_fn("crc32", |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let init = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(0) as u32;
        let Some(api) = load_zlib() else {
            return raise_exc("RuntimeError", "libz.so.1 not available");
        };
        let crc = unsafe { (api.crc32)(c_ulong::from(init), data.as_ptr(), data.len() as u32) };
        py_int_val((crc as u32) as i64)
    });

    let adler32_fn = make_fn("adler32", |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let init = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(1) as u32;
        let Some(api) = load_zlib() else {
            return raise_exc("RuntimeError", "libz.so.1 not available");
        };
        let sum = unsafe { (api.adler32)(c_ulong::from(init), data.as_ptr(), data.len() as u32) };
        py_int_val((sum as u32) as i64)
    });

    make_module(
        "zlib",
        vec![
            ("compress".to_owned(), compress_fn),
            ("decompress".to_owned(), decompress_fn),
            ("crc32".to_owned(), crc32_fn),
            ("adler32".to_owned(), adler32_fn),
            ("Z_DEFAULT_COMPRESSION".to_owned(), py_int_val(-1)),
            ("Z_BEST_SPEED".to_owned(), py_int_val(1)),
            ("Z_BEST_COMPRESSION".to_owned(), py_int_val(9)),
        ],
    )
}
