//! `zipfile` archive reader/writer and module builder.

#[allow(unused_imports)]
use super::*;

pub(super) const ZIP_STORED: i64 = 0;
pub(super) const ZIP_DEFLATED: i64 = 8;

#[derive(Clone)]
pub(super) struct ZipEntry {
    pub(super) filename: String,
    pub(super) compress_type: u16,
    pub(super) crc: u32,
    pub(super) compress_size: u32,
    pub(super) file_size: u32,
    pub(super) compressed_data: Vec<u8>,
}

pub(super) fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let arr: [u8; 2] = b.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

pub(super) fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let arr: [u8; 4] = b.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

pub(super) fn parse_zip_bytes(data: &[u8]) -> Result<Vec<ZipEntry>, String> {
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

pub(super) fn serialize_zip_bytes(entries: &[ZipEntry]) -> Vec<u8> {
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

pub(super) fn decompress_zip_entry(ent: &ZipEntry) -> Result<Vec<u8>, String> {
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

pub(super) fn wrap_zip_info(ent: &ZipEntry) -> PyVal {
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

pub(super) fn read_fileobj_bytes(v: PyVal) -> Result<Vec<u8>, String> {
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

pub(super) fn write_fileobj_bytes(v: PyVal, bytes: &[u8]) -> Result<(), String> {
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
