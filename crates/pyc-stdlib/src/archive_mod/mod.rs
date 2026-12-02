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

// =========================================================================
// Generic Compressed File Stream Wrapper (`GzipFile`, `BZ2File`, `LZMAFile`, `ZstdFile`)
// =========================================================================

#[allow(unsafe_code)]
mod codec_ffi;
mod tarfile_mod;
mod zipfile_mod;

pub(crate) use tarfile_mod::build_tarfile_module;
#[allow(unused_imports)]
use tarfile_mod::*;
#[allow(unused_imports)]
use zipfile_mod::*;
pub(crate) use zipfile_mod::{build_zipfile_module, read_zip_file_map};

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
