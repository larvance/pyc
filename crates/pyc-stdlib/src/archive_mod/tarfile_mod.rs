//! `tarfile` archive reader/writer and module builder.

#[allow(unused_imports)]
use super::*;

#[derive(Clone)]
pub(super) struct TarEntry {
    pub(super) name: String,
    pub(super) size: usize,
    pub(super) mode: u32,
    pub(super) typeflag: u8,
    pub(super) data: Vec<u8>,
}

pub(super) struct TarInfoHandle(pub(super) Arc<Mutex<TarEntry>>);

pub(super) fn parse_octal_field(slice: &[u8]) -> usize {
    let s = String::from_utf8_lossy(slice);
    let trimmed = s.trim_matches(|c: char| c == '\0' || c == ' ');
    usize::from_str_radix(trimmed, 8).unwrap_or(0)
}

pub(super) fn parse_cstr_field(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

pub(super) fn parse_tar_bytes(raw: &[u8]) -> Result<Vec<TarEntry>, String> {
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

pub(super) fn serialize_tar_bytes(entries: &[TarEntry]) -> Vec<u8> {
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

pub(super) fn detect_tar_codec(mode: &str, data: Option<&[u8]>) -> Option<CodecKind> {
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

pub(super) fn wrap_tar_info(ent: TarEntry) -> PyVal {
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
