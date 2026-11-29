//! Phase 23 `codecs` / `_codecs` Standard Library Module:
//! - Full `encode` / `decode` / `lookup` / `lookup_error` / `register` / `register_error`
//! - `CodecInfo`, `IncrementalEncoder`, `IncrementalDecoder`, `StreamReader`, `StreamWriter`
//! - `getencoder`, `getdecoder`, `getincrementalencoder`, `getincrementaldecoder`, `getreader`, `getwriter`
//! - `codecs.open`, BOM constants, and `rot_13` / `hex` / `base64` transforms.

use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

use pyc_rt::codecs::{
    decode_bytes, encode_pystr, is_known_error_handler, normalize_encoding, resolve_builtin_codec,
};
use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, with_rt, with_rt_mut};
use pyc_rt::ops;
use pyc_rt::str_storage::PyStr;
use pyc_rt::val::PyVal;

use crate::{as_str_exact, make_fn, make_module, make_native_obj, make_native_obj_with};

/// Builds the Python `codecs` / `_codecs` module.
pub(crate) fn build_codecs_module(name: &str) -> PyVal {
    let bom_utf8 = pyc_rt::heap::alloc(PyObject::Bytes(vec![0xEF, 0xBB, 0xBF]));
    let bom_utf16_le = pyc_rt::heap::alloc(PyObject::Bytes(vec![0xFF, 0xFE]));
    let bom_utf16_be = pyc_rt::heap::alloc(PyObject::Bytes(vec![0xFE, 0xFF]));
    let bom_utf32_le = pyc_rt::heap::alloc(PyObject::Bytes(vec![0xFF, 0xFE, 0x00, 0x00]));
    let bom_utf32_be = pyc_rt::heap::alloc(PyObject::Bytes(vec![0x00, 0x00, 0xFE, 0xFF]));
    let (bom_utf16, bom_utf32) = if cfg!(target_endian = "little") {
        (bom_utf16_le, bom_utf32_le)
    } else {
        (bom_utf16_be, bom_utf32_be)
    };

    let attrs = vec![
        ("BOM".to_owned(), bom_utf16),
        ("BOM_UTF8".to_owned(), bom_utf8),
        ("BOM_UTF16".to_owned(), bom_utf16),
        ("BOM_UTF16_LE".to_owned(), bom_utf16_le),
        ("BOM_UTF16_BE".to_owned(), bom_utf16_be),
        ("BOM_UTF32".to_owned(), bom_utf32),
        ("BOM_UTF32_LE".to_owned(), bom_utf32_le),
        ("BOM_UTF32_BE".to_owned(), bom_utf32_be),
        ("BOM_LE".to_owned(), bom_utf16_le),
        ("BOM_BE".to_owned(), bom_utf16_be),
        ("encode".to_owned(), make_fn("encode", codecs_encode)),
        ("decode".to_owned(), make_fn("decode", codecs_decode)),
        ("lookup".to_owned(), make_fn("lookup", codecs_lookup)),
        (
            "lookup_error".to_owned(),
            make_fn("lookup_error", codecs_lookup_error),
        ),
        ("register".to_owned(), make_fn("register", codecs_register)),
        (
            "register_error".to_owned(),
            make_fn("register_error", codecs_register_error),
        ),
        (
            "CodecInfo".to_owned(),
            make_fn("CodecInfo", make_codec_info_ctor),
        ),
        (
            "getencoder".to_owned(),
            make_fn("getencoder", |args, kw| {
                let ci = codecs_lookup(args, kw);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                ops::py_getattr(ci, "encode")
            }),
        ),
        (
            "getdecoder".to_owned(),
            make_fn("getdecoder", |args, kw| {
                let ci = codecs_lookup(args, kw);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                ops::py_getattr(ci, "decode")
            }),
        ),
        (
            "getincrementalencoder".to_owned(),
            make_fn("getincrementalencoder", |args, kw| {
                let ci = codecs_lookup(args, kw);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                ops::py_getattr(ci, "incrementalencoder")
            }),
        ),
        (
            "getincrementaldecoder".to_owned(),
            make_fn("getincrementaldecoder", |args, kw| {
                let ci = codecs_lookup(args, kw);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                ops::py_getattr(ci, "incrementaldecoder")
            }),
        ),
        (
            "getreader".to_owned(),
            make_fn("getreader", |args, kw| {
                let ci = codecs_lookup(args, kw);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                ops::py_getattr(ci, "streamreader")
            }),
        ),
        (
            "getwriter".to_owned(),
            make_fn("getwriter", |args, kw| {
                let ci = codecs_lookup(args, kw);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                ops::py_getattr(ci, "streamwriter")
            }),
        ),
        ("open".to_owned(), make_fn("open", codecs_open)),
        ("utf_8_encode".to_owned(), make_pair_encoder("utf-8")),
        ("utf_8_decode".to_owned(), make_pair_decoder("utf-8")),
        ("ascii_encode".to_owned(), make_pair_encoder("ascii")),
        ("ascii_decode".to_owned(), make_pair_decoder("ascii")),
        ("latin_1_encode".to_owned(), make_pair_encoder("latin-1")),
        ("latin_1_decode".to_owned(), make_pair_decoder("latin-1")),
        ("utf_16_encode".to_owned(), make_pair_encoder("utf-16")),
        ("utf_16_decode".to_owned(), make_pair_decoder("utf-16")),
        (
            "utf_16_le_encode".to_owned(),
            make_pair_encoder("utf-16-le"),
        ),
        (
            "utf_16_le_decode".to_owned(),
            make_pair_decoder("utf-16-le"),
        ),
        (
            "utf_16_be_encode".to_owned(),
            make_pair_encoder("utf-16-be"),
        ),
        (
            "utf_16_be_decode".to_owned(),
            make_pair_decoder("utf-16-be"),
        ),
        ("utf_32_encode".to_owned(), make_pair_encoder("utf-32")),
        ("utf_32_decode".to_owned(), make_pair_decoder("utf-32")),
        (
            "raw_unicode_escape_encode".to_owned(),
            make_pair_encoder("raw-unicode-escape"),
        ),
        (
            "raw_unicode_escape_decode".to_owned(),
            make_pair_decoder("raw-unicode-escape"),
        ),
        (
            "unicode_escape_encode".to_owned(),
            make_pair_encoder("unicode-escape"),
        ),
        (
            "unicode_escape_decode".to_owned(),
            make_pair_decoder("unicode-escape"),
        ),
    ];

    make_module(name, attrs)
}

fn rot13_str(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'a'..='m' | 'A'..='M' => ((c as u8) + 13) as char,
            'n'..='z' | 'N'..='Z' => ((c as u8) - 13) as char,
            other => other,
        })
        .collect()
}

fn codecs_encode(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let Some(&obj) = args.first() else {
        return pyc_rt::heap::raise_msg("TypeError", "encode() missing required argument 'obj'");
    };
    let enc = args
        .get(1)
        .copied()
        .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v))
        .map_or_else(|| "utf-8".to_owned(), fmt::py_str);
    let err = args
        .get(2)
        .copied()
        .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
        .map_or_else(|| "strict".to_owned(), fmt::py_str);

    let norm = normalize_encoding(&enc);
    if matches!(norm.as_str(), "rot_13" | "rot13") {
        let Some(s) = as_str_exact(obj) else {
            return pyc_rt::heap::raise_msg("TypeError", "rot_13 requires str input");
        };
        return pyc_rt::heap::make_str(rot13_str(&s));
    }
    if matches!(norm.as_str(), "hex" | "hex_codec") {
        let bs = with_rt(|_rt| {
            obj.as_obj().and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PyObject::Bytes(b) => Some(b.clone()),
                    _ => None,
                }))
                .flatten()
            })
        });
        let Some(bs) = bs else {
            return pyc_rt::heap::raise_msg("TypeError", "hex codec requires bytes");
        };
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = Vec::with_capacity(bs.len() * 2);
        for b in bs {
            out.push(HEX[(b >> 4) as usize]);
            out.push(HEX[(b & 0x0f) as usize]);
        }
        return pyc_rt::heap::alloc(PyObject::Bytes(out));
    }

    let maybe_ps = with_rt(|_rt| {
        obj.as_obj().and_then(|id| {
            (pyc_rt::arena::with_obj(id, |__o| match __o {
                PyObject::Str(s) => Some(s.clone()),
                _ => None,
            }))
            .flatten()
        })
    });
    let Some(ps) = maybe_ps else {
        return pyc_rt::heap::raise_msg("TypeError", "encode() argument 1 must be str");
    };
    match encode_pystr(&ps, &enc, &err) {
        Some(bs) => pyc_rt::heap::alloc(PyObject::Bytes(bs)),
        None => PyVal::NONE,
    }
}

fn codecs_decode(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let Some(&obj) = args.first() else {
        return pyc_rt::heap::raise_msg("TypeError", "decode() missing required argument 'obj'");
    };
    let enc = args
        .get(1)
        .copied()
        .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v))
        .map_or_else(|| "utf-8".to_owned(), fmt::py_str);
    let err = args
        .get(2)
        .copied()
        .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
        .map_or_else(|| "strict".to_owned(), fmt::py_str);

    let norm = normalize_encoding(&enc);
    if matches!(norm.as_str(), "rot_13" | "rot13") {
        let Some(s) = as_str_exact(obj) else {
            return pyc_rt::heap::raise_msg("TypeError", "rot_13 requires str input");
        };
        return pyc_rt::heap::make_str(rot13_str(&s));
    }
    if matches!(norm.as_str(), "hex" | "hex_codec") {
        let bs = with_rt(|_rt| {
            obj.as_obj().and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PyObject::Bytes(b) => Some(b.clone()),
                    _ => None,
                }))
                .flatten()
            })
        });
        let Some(bs) = bs else {
            return pyc_rt::heap::raise_msg("TypeError", "hex codec requires bytes");
        };
        if bs.len() % 2 != 0 {
            return pyc_rt::heap::raise_msg("ValueError", "Odd-length string");
        }
        let mut out = Vec::with_capacity(bs.len() / 2);
        let hex_val = |b: u8| -> Option<u8> {
            match b {
                b'0'..=b'9' => Some(b - b'0'),
                b'a'..=b'f' => Some(b - b'a' + 10),
                b'A'..=b'F' => Some(b - b'A' + 10),
                _ => None,
            }
        };
        for pair in bs.as_chunks::<2>().0 {
            let (Some(hi), Some(lo)) = (hex_val(pair[0]), hex_val(pair[1])) else {
                return pyc_rt::heap::raise_msg("ValueError", "Non-hexadecimal digit found");
            };
            out.push((hi << 4) | lo);
        }
        return pyc_rt::heap::alloc(PyObject::Bytes(out));
    }

    let bs = with_rt(|_rt| {
        obj.as_obj().and_then(|id| {
            (pyc_rt::arena::with_obj(id, |__o| match __o {
                PyObject::Bytes(b) => Some(b.clone()),
                _ => None,
            }))
            .flatten()
        })
    });
    let Some(bs) = bs else {
        return pyc_rt::heap::raise_msg("TypeError", "decode() argument 1 must be bytes");
    };
    match decode_bytes(&bs, &enc, &err) {
        Some(ps) => pyc_rt::heap::make_pystr(ps),
        None => PyVal::NONE,
    }
}

fn make_pair_encoder(enc_name: &'static str) -> PyVal {
    make_fn("encode", move |args, _| {
        let Some(&sval) = args.first() else {
            return pyc_rt::heap::raise_msg("TypeError", "encode() requires a str argument");
        };
        let err = args
            .get(1)
            .map_or_else(|| "strict".to_owned(), |&v| fmt::py_str(v));
        let ps = with_rt(|_rt| {
            sval.as_obj().and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PyObject::Str(s) => Some(s.clone()),
                    _ => None,
                }))
                .flatten()
            })
        });
        let Some(ps) = ps else {
            return pyc_rt::heap::raise_msg("TypeError", "encode() requires a str argument");
        };
        let char_len = ps.char_len() as i64;
        match encode_pystr(&ps, enc_name, &err) {
            Some(bs) => with_rt_mut(|rt| {
                let bv = rt.alloc(PyObject::Bytes(bs));
                let lv = rt.make_int(char_len);
                rt.alloc(PyObject::Tuple(vec![bv, lv]))
            }),
            None => PyVal::NONE,
        }
    })
}

fn make_pair_decoder(enc_name: &'static str) -> PyVal {
    make_fn("decode", move |args, _| {
        let Some(&bval) = args.first() else {
            return pyc_rt::heap::raise_msg("TypeError", "decode() requires bytes");
        };
        let err = args
            .get(1)
            .map_or_else(|| "strict".to_owned(), |&v| fmt::py_str(v));
        let bs = with_rt(|_rt| {
            bval.as_obj().and_then(|id| {
                (pyc_rt::arena::with_obj(id, |__o| match __o {
                    PyObject::Bytes(b) => Some(b.clone()),
                    _ => None,
                }))
                .flatten()
            })
        });
        let Some(bs) = bs else {
            return pyc_rt::heap::raise_msg("TypeError", "decode() requires bytes");
        };
        let blen = bs.len() as i64;
        match decode_bytes(&bs, enc_name, &err) {
            Some(ps) => with_rt_mut(|rt| {
                let sv = rt.make_pystr(ps);
                let lv = rt.make_int(blen);
                rt.alloc(PyObject::Tuple(vec![sv, lv]))
            }),
            None => PyVal::NONE,
        }
    })
}

fn make_incremental_encoder_ctor(enc_name: &'static str) -> PyVal {
    make_fn("IncrementalEncoder", move |args, kw| {
        let err = args
            .first()
            .copied()
            .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
            .map_or_else(|| "strict".to_owned(), fmt::py_str);
        let state = Arc::new(Mutex::new((err, false)));
        let st_enc = Arc::clone(&state);
        let st_rst = Arc::clone(&state);
        let encode_m = make_fn("encode", move |a, kw| {
            let Some(&sval) = a.first() else {
                return pyc_rt::heap::alloc(PyObject::Bytes(Vec::new()));
            };
            let _final = a
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "final").map(|(_, v)| *v))
                .is_some_and(ops::py_truthy);
            let ps = with_rt(|_rt| {
                sval.as_obj().and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) => Some(s.clone()),
                        _ => None,
                    }))
                    .flatten()
                })
            })
            .unwrap_or_else(PyStr::empty);
            let (errors, already_bom) = st_enc
                .lock()
                .map(|mut g| {
                    let prev = g.1;
                    g.1 = true;
                    (g.0.clone(), prev)
                })
                .unwrap_or_else(|_| ("strict".to_owned(), false));
            // For UTF-8-sig / UTF-16 / UTF-32, only emit BOM on first chunk.
            let eff_enc = if already_bom {
                match enc_name {
                    "utf-8-sig" => "utf-8",
                    "utf-16" => {
                        if cfg!(target_endian = "little") {
                            "utf-16-le"
                        } else {
                            "utf-16-be"
                        }
                    }
                    "utf-32" => {
                        if cfg!(target_endian = "little") {
                            "utf-32-le"
                        } else {
                            "utf-32-be"
                        }
                    }
                    other => other,
                }
            } else {
                enc_name
            };
            match encode_pystr(&ps, eff_enc, &errors) {
                Some(bs) => pyc_rt::heap::alloc(PyObject::Bytes(bs)),
                None => PyVal::NONE,
            }
        });
        let reset_m = make_fn("reset", move |_, _| {
            if let Ok(mut g) = st_rst.lock() {
                g.1 = false;
            }
            PyVal::NONE
        });
        let err_val = with_rt_mut(|rt| {
            let e = state
                .lock()
                .map(|g| g.0.clone())
                .unwrap_or_else(|_| "strict".to_owned());
            rt.make_str(e)
        });
        make_native_obj(
            "IncrementalEncoder",
            vec![
                ("encode".to_owned(), encode_m),
                ("reset".to_owned(), reset_m),
                ("errors".to_owned(), err_val),
            ],
        )
    })
}

fn make_incremental_decoder_ctor(enc_name: &'static str) -> PyVal {
    make_fn("IncrementalDecoder", move |args, kw| {
        let err = args
            .first()
            .copied()
            .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
            .map_or_else(|| "strict".to_owned(), fmt::py_str);
        // State: `(errors, pending_bytes, bom_consumed)`
        let state: Arc<Mutex<(String, Vec<u8>, bool)>> =
            Arc::new(Mutex::new((err, Vec::new(), false)));
        let st_dec = Arc::clone(&state);
        let st_rst = Arc::clone(&state);
        let decode_m = make_fn("decode", move |a, kw| {
            let chunk = a
                .first()
                .and_then(|&v| {
                    with_rt(|_rt| {
                        v.as_obj().and_then(|id| {
                            (pyc_rt::arena::with_obj(id, |__o| match __o {
                                PyObject::Bytes(b) => Some(b.clone()),
                                _ => None,
                            }))
                            .flatten()
                        })
                    })
                })
                .unwrap_or_default();
            let is_final = a
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "final").map(|(_, v)| *v))
                .is_some_and(ops::py_truthy);
            let (errors, buf, bom_done) = st_dec
                .lock()
                .map(|mut g| {
                    g.1.extend_from_slice(&chunk);
                    (g.0.clone(), std::mem::take(&mut g.1), g.2)
                })
                .unwrap_or_else(|_| ("strict".to_owned(), chunk, false));

            if buf.is_empty() {
                return pyc_rt::heap::make_str("");
            }

            // Buffer incomplete trailing UTF-8 / UTF-16 / UTF-32 code units until `final=True`.
            let (to_decode, remainder): (&[u8], &[u8]) = if is_final {
                (&buf[..], &[])
            } else {
                match enc_name {
                    "utf-8" | "utf-8-sig" => match std::str::from_utf8(&buf) {
                        Ok(_) => (&buf[..], &[]),
                        Err(e) if e.error_len().is_none() => {
                            let split = e.valid_up_to();
                            (&buf[..split], &buf[split..])
                        }
                        Err(_) => (&buf[..], &[]),
                    },
                    "utf-16" | "utf-16-le" | "utf-16-be" => {
                        let split = buf.len() & !1;
                        (&buf[..split], &buf[split..])
                    }
                    "utf-32" | "utf-32-le" | "utf-32-be" => {
                        let split = buf.len() & !3;
                        (&buf[..split], &buf[split..])
                    }
                    _ => (&buf[..], &[]),
                }
            };
            if let Ok(mut g) = st_dec.lock() {
                g.1.extend_from_slice(remainder);
                if !to_decode.is_empty() {
                    g.2 = true;
                }
            }
            if to_decode.is_empty() {
                return pyc_rt::heap::make_str("");
            }
            let eff_enc = if bom_done && enc_name == "utf-8-sig" {
                "utf-8"
            } else {
                enc_name
            };
            match decode_bytes(to_decode, eff_enc, &errors) {
                Some(ps) => pyc_rt::heap::make_pystr(ps),
                None => PyVal::NONE,
            }
        });
        let reset_m = make_fn("reset", move |_, _| {
            if let Ok(mut g) = st_rst.lock() {
                g.1.clear();
                g.2 = false;
            }
            PyVal::NONE
        });
        let err_val = with_rt_mut(|rt| {
            let e = state
                .lock()
                .map(|g| g.0.clone())
                .unwrap_or_else(|_| "strict".to_owned());
            rt.make_str(e)
        });
        make_native_obj(
            "IncrementalDecoder",
            vec![
                ("decode".to_owned(), decode_m),
                ("reset".to_owned(), reset_m),
                ("errors".to_owned(), err_val),
            ],
        )
    })
}

fn make_stream_reader_ctor(enc_name: &'static str) -> PyVal {
    make_fn("StreamReader", move |args, _| {
        let stream = args.first().copied().unwrap_or(PyVal::NONE);
        let errors = args
            .get(1)
            .map_or_else(|| "strict".to_owned(), |&v| fmt::py_str(v));
        let err_for_read = errors.clone();
        let read_m = make_fn("read", move |a, _| {
            let read_fn = ops::py_getattr(stream, "read");
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let raw = ops::call_value(read_fn, a, &[]);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let bs = with_rt(|_rt| {
                raw.as_obj().and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        PyObject::Bytes(b) => Some(b.clone()),
                        _ => None,
                    }))
                    .flatten()
                })
            })
            .unwrap_or_default();
            match decode_bytes(&bs, enc_name, &err_for_read) {
                Some(ps) => pyc_rt::heap::make_pystr(ps),
                None => PyVal::NONE,
            }
        });
        let err_val = pyc_rt::heap::make_str(errors);
        make_native_obj(
            "StreamReader",
            vec![
                ("stream".to_owned(), stream),
                ("errors".to_owned(), err_val),
                ("read".to_owned(), read_m),
            ],
        )
    })
}

fn make_stream_writer_ctor(enc_name: &'static str) -> PyVal {
    make_fn("StreamWriter", move |args, _| {
        let stream = args.first().copied().unwrap_or(PyVal::NONE);
        let errors = args
            .get(1)
            .map_or_else(|| "strict".to_owned(), |&v| fmt::py_str(v));
        let err_for_write = errors.clone();
        let write_m = make_fn("write", move |a, _| {
            let Some(&sval) = a.first() else {
                return PyVal::NONE;
            };
            let ps = with_rt(|_rt| {
                sval.as_obj().and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) => Some(s.clone()),
                        _ => None,
                    }))
                    .flatten()
                })
            })
            .unwrap_or_else(PyStr::empty);
            let Some(bs) = encode_pystr(&ps, enc_name, &err_for_write) else {
                return PyVal::NONE;
            };
            let bv = pyc_rt::heap::alloc(PyObject::Bytes(bs));
            let wfn = ops::py_getattr(stream, "write");
            if ops::has_exc() {
                return PyVal::NONE;
            }
            ops::call_value(wfn, &[bv], &[])
        });
        let err_val = pyc_rt::heap::make_str(errors);
        make_native_obj(
            "StreamWriter",
            vec![
                ("stream".to_owned(), stream),
                ("errors".to_owned(), err_val),
                ("write".to_owned(), write_m),
            ],
        )
    })
}

fn make_codec_info_ctor(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let get = |idx: usize, key: &str| -> PyVal {
        args.get(idx)
            .copied()
            .or_else(|| kw.iter().find(|(k, _)| k == key).map(|(_, v)| *v))
            .unwrap_or(PyVal::NONE)
    };
    let encode = get(0, "encode");
    let decode = get(1, "decode");
    let streamreader = get(2, "streamreader");
    let streamwriter = get(3, "streamwriter");
    let incrementalencoder = get(4, "incrementalencoder");
    let incrementaldecoder = get(5, "incrementaldecoder");
    let name = get(6, "name");
    make_native_obj(
        "CodecInfo",
        vec![
            ("name".to_owned(), name),
            ("encode".to_owned(), encode),
            ("decode".to_owned(), decode),
            ("streamreader".to_owned(), streamreader),
            ("streamwriter".to_owned(), streamwriter),
            ("incrementalencoder".to_owned(), incrementalencoder),
            ("incrementaldecoder".to_owned(), incrementaldecoder),
        ],
    )
}

fn codecs_lookup(args: &[PyVal], _kw: &[(String, PyVal)]) -> PyVal {
    let Some(&enc_v) = args.first() else {
        return pyc_rt::heap::raise_msg("TypeError", "lookup() takes exactly 1 argument");
    };
    let encoding = fmt::py_str(enc_v);
    if let Some(codec) = resolve_builtin_codec(&encoding) {
        let cname = codec.canonical_name();
        let name_v = pyc_rt::heap::make_str(cname);
        return make_native_obj(
            "CodecInfo",
            vec![
                ("name".to_owned(), name_v),
                ("encode".to_owned(), make_pair_encoder(cname)),
                ("decode".to_owned(), make_pair_decoder(cname)),
                (
                    "incrementalencoder".to_owned(),
                    make_incremental_encoder_ctor(cname),
                ),
                (
                    "incrementaldecoder".to_owned(),
                    make_incremental_decoder_ctor(cname),
                ),
                ("streamreader".to_owned(), make_stream_reader_ctor(cname)),
                ("streamwriter".to_owned(), make_stream_writer_ctor(cname)),
            ],
        );
    }

    // Query registered custom search functions.
    let norm = normalize_encoding(&encoding);
    let search_fns = with_rt(|rt| rt.custom_codec_search.clone());
    let norm_val = pyc_rt::heap::make_str(norm);
    for sfn in search_fns {
        let res = ops::call_value(sfn, &[norm_val], &[]);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        if !res.is_none() {
            return res;
        }
    }
    pyc_rt::heap::raise_msg("LookupError", format!("unknown encoding: {encoding}"))
}

fn codecs_lookup_error(args: &[PyVal], _kw: &[(String, PyVal)]) -> PyVal {
    let Some(&name_v) = args.first() else {
        return pyc_rt::heap::raise_msg("TypeError", "lookup_error() takes 1 argument");
    };
    let name = fmt::py_str(name_v);
    if let Some(custom) = with_rt(|rt| rt.custom_error_handlers.get(&name).copied()) {
        return custom;
    }
    if is_known_error_handler(&name) {
        let hname = name.clone();
        return make_fn(&name, move |_, _| pyc_rt::heap::make_str(hname.clone()));
    }
    with_rt_mut(|rt| {
        rt.raise_msg(
            "LookupError",
            format!("unknown error handler name '{name}'"),
        )
    })
}

fn codecs_register(args: &[PyVal], _kw: &[(String, PyVal)]) -> PyVal {
    let Some(&search_fn) = args.first() else {
        return pyc_rt::heap::raise_msg("TypeError", "register() takes 1 argument");
    };
    with_rt_mut(|rt| {
        rt.inc_ref_val(search_fn);
        rt.custom_codec_search.push(search_fn);
    });
    PyVal::NONE
}

fn codecs_register_error(args: &[PyVal], _kw: &[(String, PyVal)]) -> PyVal {
    if args.len() < 2 {
        return pyc_rt::heap::raise_msg("TypeError", "register_error() takes 2 arguments");
    }
    let name = fmt::py_str(args[0]);
    let handler = args[1];
    with_rt_mut(|rt| {
        rt.inc_ref_val(handler);
        rt.custom_error_handlers.insert(name, handler);
    });
    PyVal::NONE
}

struct CodecFileState {
    file: Option<std::fs::File>,
    encoding: String,
    errors: String,
    binary: bool,
}

fn codecs_open(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let Some(&path_v) = args.first() else {
        return pyc_rt::heap::raise_msg("TypeError", "codecs.open() requires filename");
    };
    let path = fmt::py_str(path_v);
    let mode = args
        .get(1)
        .copied()
        .or_else(|| kw.iter().find(|(k, _)| k == "mode").map(|(_, v)| *v))
        .map_or_else(|| "r".to_owned(), fmt::py_str);
    let encoding = args
        .get(2)
        .copied()
        .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v))
        .filter(|v| !v.is_none())
        .map(fmt::py_str);
    let errors = args
        .get(3)
        .copied()
        .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
        .map_or_else(|| "strict".to_owned(), fmt::py_str);

    let binary = encoding.is_none() && mode.contains('b');
    let enc = encoding.unwrap_or_else(|| "utf-8".to_owned());

    let mut opts = OpenOptions::new();
    if mode.contains('w') {
        opts.write(true).create(true).truncate(true);
    } else if mode.contains('a') {
        opts.write(true).create(true).append(true);
    } else if mode.contains('x') {
        opts.write(true).create_new(true);
    } else {
        opts.read(true);
    }
    if mode.contains('+') {
        opts.read(true).write(true);
    }
    let file = match opts.open(&path) {
        Ok(f) => f,
        Err(e) => return pyc_rt::heap::raise_msg("OSError", format!("{path}: {e}")),
    };

    let state = Arc::new(Mutex::new(CodecFileState {
        file: Some(file),
        encoding: enc.clone(),
        errors,
        binary,
    }));
    let st_read = Arc::clone(&state);
    let st_write = Arc::clone(&state);
    let st_close = Arc::clone(&state);

    let read_fn = make_fn("read", move |_, _| {
        let mut buf = Vec::new();
        let (enc, err, bin) = {
            let Ok(mut g) = st_read.lock() else {
                return PyVal::NONE;
            };
            let Some(ref mut f) = g.file else {
                return pyc_rt::heap::raise_msg("ValueError", "I/O operation on closed file");
            };
            if let Err(e) = f.read_to_end(&mut buf) {
                return pyc_rt::heap::raise_msg("OSError", e.to_string());
            }
            (g.encoding.clone(), g.errors.clone(), g.binary)
        };
        if bin {
            return pyc_rt::heap::alloc(PyObject::Bytes(buf));
        }
        match decode_bytes(&buf, &enc, &err) {
            Some(ps) => pyc_rt::heap::make_pystr(ps),
            None => PyVal::NONE,
        }
    });

    let write_fn = make_fn("write", move |a, _| {
        let Some(&data_v) = a.first() else {
            return pyc_rt::heap::make_int(0);
        };
        let (enc, err, bin) = {
            let Ok(g) = st_write.lock() else {
                return PyVal::NONE;
            };
            (g.encoding.clone(), g.errors.clone(), g.binary)
        };
        let bytes = if bin {
            with_rt(|_rt| {
                data_v.as_obj().and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        PyObject::Bytes(b) => Some(b.clone()),
                        _ => None,
                    }))
                    .flatten()
                })
            })
            .unwrap_or_default()
        } else {
            let ps = with_rt(|_rt| {
                data_v.as_obj().and_then(|id| {
                    (pyc_rt::arena::with_obj(id, |__o| match __o {
                        PyObject::Str(s) => Some(s.clone()),
                        _ => None,
                    }))
                    .flatten()
                })
            })
            .unwrap_or_else(PyStr::empty);
            match encode_pystr(&ps, &enc, &err) {
                Some(bs) => bs,
                None => return PyVal::NONE,
            }
        };
        let written = bytes.len() as i64;
        if let Ok(mut g) = st_write.lock() {
            let Some(ref mut f) = g.file else {
                return pyc_rt::heap::raise_msg("ValueError", "I/O operation on closed file");
            };
            if let Err(e) = f.write_all(&bytes) {
                return pyc_rt::heap::raise_msg("OSError", e.to_string());
            }
        }
        pyc_rt::heap::make_int(written)
    });

    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut g) = st_close.lock() {
            g.file = None;
        }
        PyVal::NONE
    });
    let close_for_exit = close_fn;
    let exit_fn = make_fn("__exit__", move |_, _| {
        let _ = ops::call_value(close_for_exit, &[], &[]);
        PyVal::FALSE
    });
    let enc_val = pyc_rt::heap::make_str(enc);
    let obj_holder: Arc<Mutex<PyVal>> = Arc::new(Mutex::new(PyVal::NONE));
    let holder_enter = Arc::clone(&obj_holder);
    let enter_fn = make_fn("__enter__", move |_, _| {
        holder_enter.lock().map(|g| *g).unwrap_or(PyVal::NONE)
    });

    let file_obj = make_native_obj_with(
        "StreamReaderWriter",
        vec![
            ("read".to_owned(), read_fn),
            ("write".to_owned(), write_fn),
            ("close".to_owned(), close_fn),
            ("encoding".to_owned(), enc_val),
            ("__enter__".to_owned(), enter_fn),
            ("__exit__".to_owned(), exit_fn),
        ],
        state,
    );
    if let Ok(mut g) = obj_holder.lock() {
        *g = file_obj;
    }
    file_obj
}
