//! Built-in `bytes`, threading, descriptor, generator, exception, context, and frame methods.

#[allow(unused_imports)]
use super::*;
use crate::val::ObjId;

pub(super) fn call_bytes_other_method(
    rid: ObjId,
    kind: BuiltinMethodKind,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> PyVal {
    match kind {
        // ---------------- bytes methods ----------------
        BuiltinMethodKind::BytesDecode => {
            let bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            let enc = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "encoding").map(|(_, v)| *v))
                .map_or_else(|| "utf-8".to_owned(), fmt::py_str);
            let err = args
                .get(1)
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "errors").map(|(_, v)| *v))
                .map_or_else(|| "strict".to_owned(), fmt::py_str);
            match crate::codecs::decode_bytes(&bs, &enc, &err) {
                Some(ps) => crate::heap::make_pystr(ps),
                None => PyVal::NONE,
            }
        }
        BuiltinMethodKind::BytesHex => {
            let bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            let sep = args.first().map(|&v| fmt::py_str(v));
            let bps = args
                .get(1)
                .and_then(|&v| crate::heap::as_i64(v))
                .unwrap_or(1);
            let mut out = String::with_capacity(bs.len() * 2 + bs.len());
            let step = bps.unsigned_abs().max(1) as usize;
            let len = bs.len();
            for (idx, &b) in bs.iter().enumerate() {
                if let Some(ref sp) = sep
                    && idx > 0
                {
                    let insert_sep = if bps > 0 {
                        (len - idx).is_multiple_of(step)
                    } else {
                        idx.is_multiple_of(step)
                    };
                    if insert_sep {
                        out.push_str(sp);
                    }
                }
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
            crate::heap::make_str(out)
        }
        BuiltinMethodKind::BytesUpper => {
            let mut bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            bs.make_ascii_uppercase();
            crate::heap::alloc(PyObject::Bytes(bs))
        }
        BuiltinMethodKind::BytesLower => {
            let mut bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            bs.make_ascii_lowercase();
            crate::heap::alloc(PyObject::Bytes(bs))
        }
        BuiltinMethodKind::BytesStrip
        | BuiltinMethodKind::BytesLStrip
        | BuiltinMethodKind::BytesRStrip => {
            let bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            let chars: Option<Vec<u8>> = args.first().filter(|v| !v.is_none()).and_then(|&v| {
                v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Bytes(b) => Some(b.clone()),
                        _ => None,
                    }))
                    .flatten()
                })
            });
            let is_match = |b: u8| match &chars {
                Some(cs) => cs.contains(&b),
                None => b.is_ascii_whitespace(),
            };
            let mut lo = 0usize;
            let mut hi = bs.len();
            if matches!(
                kind,
                BuiltinMethodKind::BytesStrip | BuiltinMethodKind::BytesLStrip
            ) {
                while lo < hi && is_match(bs[lo]) {
                    lo += 1;
                }
            }
            if matches!(
                kind,
                BuiltinMethodKind::BytesStrip | BuiltinMethodKind::BytesRStrip
            ) {
                while hi > lo && is_match(bs[hi - 1]) {
                    hi -= 1;
                }
            }
            crate::heap::alloc(PyObject::Bytes(bs[lo..hi].to_vec()))
        }
        BuiltinMethodKind::BytesSplit | BuiltinMethodKind::BytesRSplit => {
            let bs = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            let maxsplit = args
                .get(1)
                .and_then(|&v| crate::heap::as_i64(v))
                .unwrap_or(-1);
            let sep: Option<Vec<u8>> = args.first().filter(|v| !v.is_none()).and_then(|&v| {
                v.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Bytes(b) => Some(b.clone()),
                        _ => None,
                    }))
                    .flatten()
                })
            });
            let mut parts: Vec<Vec<u8>> = Vec::new();
            match sep {
                Some(sp) => {
                    if sp.is_empty() {
                        return crate::heap::raise_msg("ValueError", "empty separator");
                    }
                    if kind == BuiltinMethodKind::BytesSplit {
                        let mut cur = bs.as_slice();
                        let mut splits = 0i64;
                        while maxsplit < 0 || splits < maxsplit {
                            if let Some(pos) =
                                cur.windows(sp.len()).position(|w| w == sp.as_slice())
                            {
                                parts.push(cur[..pos].to_vec());
                                cur = &cur[pos + sp.len()..];
                                splits += 1;
                            } else {
                                break;
                            }
                        }
                        parts.push(cur.to_vec());
                    } else {
                        let mut cur = bs.as_slice();
                        let mut splits = 0i64;
                        while maxsplit < 0 || splits < maxsplit {
                            if let Some(pos) =
                                cur.windows(sp.len()).rposition(|w| w == sp.as_slice())
                            {
                                parts.push(cur[pos + sp.len()..].to_vec());
                                cur = &cur[..pos];
                                splits += 1;
                            } else {
                                break;
                            }
                        }
                        parts.push(cur.to_vec());
                        parts.reverse();
                    }
                }
                None => {
                    let mut i = 0;
                    while i < bs.len() {
                        while i < bs.len() && bs[i].is_ascii_whitespace() {
                            i += 1;
                        }
                        if i >= bs.len() {
                            break;
                        }
                        let start = i;
                        while i < bs.len() && !bs[i].is_ascii_whitespace() {
                            i += 1;
                        }
                        parts.push(bs[start..i].to_vec());
                    }
                }
            }
            {
                let vals: Vec<PyVal> = parts
                    .into_iter()
                    .map(|p| crate::heap::alloc(PyObject::Bytes(p)))
                    .collect();
                crate::heap::make_list(vals)
            }
        }
        BuiltinMethodKind::BytesJoin => {
            let sep = (crate::arena::with_obj(rid, |__o| match __o {
                PyObject::Bytes(b) => b.clone(),
                _ => Vec::new(),
            }))
            .unwrap_or(Vec::new());
            let Some(&iter_v) = args.first() else {
                return crate::heap::raise_msg("TypeError", "join() requires an iterable");
            };
            let items = ops::collect_iterable(iter_v);
            if ops::has_exc() {
                return PyVal::NONE;
            }
            let mut out = Vec::new();
            for (idx, item) in items.into_iter().enumerate() {
                if idx > 0 {
                    out.extend_from_slice(&sep);
                }
                let maybe_b = item.as_obj().and_then(|id| {
                    (crate::arena::with_obj(id, |__o| match __o {
                        PyObject::Bytes(b) => Some(b.clone()),
                        _ => None,
                    }))
                    .flatten()
                });
                match maybe_b {
                    Some(b) => out.extend_from_slice(&b),
                    None => {
                        return crate::heap::raise_msg(
                            "TypeError",
                            "sequence item: expected a bytes-like object",
                        );
                    }
                }
            }
            crate::heap::alloc(PyObject::Bytes(out))
        }
        BuiltinMethodKind::BytesReplace => {
            if args.len() < 2 {
                return crate::heap::raise_msg("TypeError", "replace() requires 2 args");
            }
            let (bs, old, new, count) = {
                let bs = (crate::arena::with_obj(rid, |__o| match __o {
                    PyObject::Bytes(b) => b.clone(),
                    _ => Vec::new(),
                }))
                .unwrap_or(Vec::new());
                let old = args[0]
                    .as_obj()
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Bytes(b) => Some(b.clone()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                let new = args[1]
                    .as_obj()
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Bytes(b) => Some(b.clone()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                let cnt = args
                    .get(2)
                    .and_then(|&v| crate::heap::as_i64(v))
                    .unwrap_or(-1);
                (bs, old, new, cnt)
            };
            let mut out = Vec::with_capacity(bs.len());
            if old.is_empty() {
                let mut done = 0i64;
                for &b in &bs {
                    if count < 0 || done < count {
                        out.extend_from_slice(&new);
                        done += 1;
                    }
                    out.push(b);
                }
                if count < 0 || done < count {
                    out.extend_from_slice(&new);
                }
            } else {
                let mut cur = bs.as_slice();
                let mut done = 0i64;
                while count < 0 || done < count {
                    if let Some(pos) = cur.windows(old.len()).position(|w| w == old.as_slice()) {
                        out.extend_from_slice(&cur[..pos]);
                        out.extend_from_slice(&new);
                        cur = &cur[pos + old.len()..];
                        done += 1;
                    } else {
                        break;
                    }
                }
                out.extend_from_slice(cur);
            }
            crate::heap::alloc(PyObject::Bytes(out))
        }
        BuiltinMethodKind::BytesStartsWith | BuiltinMethodKind::BytesEndsWith => {
            let (bs, pat) = {
                let bs = (crate::arena::with_obj(rid, |__o| match __o {
                    PyObject::Bytes(b) => b.clone(),
                    _ => Vec::new(),
                }))
                .unwrap_or(Vec::new());
                let pat = args
                    .first()
                    .and_then(|&v| v.as_obj())
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Bytes(b) => Some(b.clone()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                (bs, pat)
            };
            let ok = if kind == BuiltinMethodKind::BytesStartsWith {
                bs.starts_with(&pat)
            } else {
                bs.ends_with(&pat)
            };
            PyVal::from_bool(ok)
        }
        BuiltinMethodKind::BytesFind
        | BuiltinMethodKind::BytesRFind
        | BuiltinMethodKind::BytesIndex
        | BuiltinMethodKind::BytesCount => {
            let (bs, sub) = {
                let bs = (crate::arena::with_obj(rid, |__o| match __o {
                    PyObject::Bytes(b) => b.clone(),
                    _ => Vec::new(),
                }))
                .unwrap_or(Vec::new());
                let sub = args
                    .first()
                    .and_then(|&v| {
                        if let Some(n) = crate::heap::as_i64(v)
                            && (0..=255).contains(&n)
                        {
                            return Some(vec![n as u8]);
                        }
                        v.as_obj().and_then(|id| {
                            (crate::arena::with_obj(id, |__o| match __o {
                                PyObject::Bytes(b) => Some(b.clone()),
                                _ => None,
                            }))
                            .flatten()
                        })
                    })
                    .unwrap_or_default();
                (bs, sub)
            };
            if kind == BuiltinMethodKind::BytesCount {
                let cnt = if sub.is_empty() {
                    bs.len() + 1
                } else {
                    let mut i = 0;
                    let mut c = 0;
                    while i + sub.len() <= bs.len() {
                        if &bs[i..i + sub.len()] == sub.as_slice() {
                            c += 1;
                            i += sub.len();
                        } else {
                            i += 1;
                        }
                    }
                    c
                };
                return crate::heap::make_int(cnt as i64);
            }
            let found = if sub.is_empty() {
                Some(if kind == BuiltinMethodKind::BytesRFind {
                    bs.len()
                } else {
                    0
                })
            } else if kind == BuiltinMethodKind::BytesRFind {
                bs.windows(sub.len()).rposition(|w| w == sub.as_slice())
            } else {
                bs.windows(sub.len()).position(|w| w == sub.as_slice())
            };
            match found {
                Some(pos) => crate::heap::make_int(pos as i64),
                None if kind == BuiltinMethodKind::BytesIndex => {
                    crate::heap::raise_msg("ValueError", "subsection not found")
                }
                None => crate::heap::make_int(-1),
            }
        }
        BuiltinMethodKind::BytesRemovePrefix | BuiltinMethodKind::BytesRemoveSuffix => {
            let (bs, pat) = {
                let bs = (crate::arena::with_obj(rid, |__o| match __o {
                    PyObject::Bytes(b) => b.clone(),
                    _ => Vec::new(),
                }))
                .unwrap_or(Vec::new());
                let pat = args
                    .first()
                    .and_then(|&v| v.as_obj())
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Bytes(b) => Some(b.clone()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                (bs, pat)
            };
            let out = if kind == BuiltinMethodKind::BytesRemovePrefix {
                bs.strip_prefix(pat.as_slice()).unwrap_or(&bs).to_vec()
            } else {
                bs.strip_suffix(pat.as_slice()).unwrap_or(&bs).to_vec()
            };
            crate::heap::alloc(PyObject::Bytes(out))
        }
        BuiltinMethodKind::BytesPartition | BuiltinMethodKind::BytesRPartition => {
            let (bs, sep) = {
                let bs = (crate::arena::with_obj(rid, |__o| match __o {
                    PyObject::Bytes(b) => b.clone(),
                    _ => Vec::new(),
                }))
                .unwrap_or(Vec::new());
                let sep = args
                    .first()
                    .and_then(|&v| v.as_obj())
                    .and_then(|id| {
                        (crate::arena::with_obj(id, |__o| match __o {
                            PyObject::Bytes(b) => Some(b.clone()),
                            _ => None,
                        }))
                        .flatten()
                    })
                    .unwrap_or_default();
                (bs, sep)
            };
            if sep.is_empty() {
                return crate::heap::raise_msg("ValueError", "empty separator");
            }
            let pos = if kind == BuiltinMethodKind::BytesPartition {
                bs.windows(sep.len()).position(|w| w == sep.as_slice())
            } else {
                bs.windows(sep.len()).rposition(|w| w == sep.as_slice())
            };
            let (a, b, c) = match pos {
                Some(p) => (bs[..p].to_vec(), sep.clone(), bs[p + sep.len()..].to_vec()),
                None if kind == BuiltinMethodKind::BytesPartition => (bs, Vec::new(), Vec::new()),
                None => (Vec::new(), Vec::new(), bs),
            };
            {
                let va = crate::heap::alloc(PyObject::Bytes(a));
                let vb = crate::heap::alloc(PyObject::Bytes(b));
                let vc = crate::heap::alloc(PyObject::Bytes(c));
                crate::heap::alloc(PyObject::Tuple(vec![va, vb, vc]))
            }
        }

        // ---------------- Phase 6: threading & queue methods ----------------
        BuiltinMethodKind::ThreadStart => threading::thread_start(rid),
        BuiltinMethodKind::ThreadJoin => threading::thread_join(rid),
        BuiltinMethodKind::ThreadIsAlive => threading::thread_is_alive(rid),
        BuiltinMethodKind::LockAcquire => {
            let blocking = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "blocking").map(|(_, v)| *v))
                .is_none_or(ops::py_truthy);
            threading::lock_acquire(rid, blocking)
        }
        BuiltinMethodKind::LockRelease => threading::lock_release(rid),
        BuiltinMethodKind::LockEnter => threading::lock_acquire(rid, true),
        BuiltinMethodKind::LockExit => {
            let _ = threading::lock_release(rid);
            PyVal::FALSE
        }
        BuiltinMethodKind::EventSet => threading::event_set(rid),
        BuiltinMethodKind::EventClear => threading::event_clear(rid),
        BuiltinMethodKind::EventIsSet => threading::event_is_set(rid),
        BuiltinMethodKind::EventWait => {
            let timeout = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "timeout").map(|(_, v)| *v))
                .filter(|v| !v.is_none())
                .and_then(crate::heap::as_f64);
            threading::event_wait(rid, timeout)
        }
        BuiltinMethodKind::QueuePut => {
            let val = args.first().copied().unwrap_or(PyVal::NONE);
            threading::queue_put(rid, val)
        }
        BuiltinMethodKind::QueueGet => {
            let block = args
                .first()
                .copied()
                .or_else(|| kw.iter().find(|(k, _)| k == "block").map(|(_, v)| *v))
                .is_none_or(ops::py_truthy);
            threading::queue_get(rid, block)
        }
        BuiltinMethodKind::QueueEmpty => threading::queue_empty(rid),
        BuiltinMethodKind::QueueQsize => threading::queue_qsize(rid),

        // ---------------- Phase 7: property decorator methods ----------------
        BuiltinMethodKind::PropGetter
        | BuiltinMethodKind::PropSetter
        | BuiltinMethodKind::PropDeleter => {
            let new_fn = args.first().copied().filter(|v| !v.is_none());
            {
                let (mut fget, mut fset, mut fdel, doc) =
                    (crate::arena::with_obj(rid, |__o| match __o {
                        PyObject::Property {
                            fget,
                            fset,
                            fdel,
                            doc,
                        } => (*fget, *fset, *fdel, *doc),
                        _ => (None, None, None, None),
                    }))
                    .unwrap_or((None, None, None, None));
                match kind {
                    BuiltinMethodKind::PropGetter => fget = new_fn,
                    BuiltinMethodKind::PropSetter => fset = new_fn,
                    BuiltinMethodKind::PropDeleter => fdel = new_fn,
                    _ => {}
                }
                crate::heap::alloc(PyObject::Property {
                    fget,
                    fset,
                    fdel,
                    doc,
                })
            }
        }

        // ---------------- Phase 8: generators, coroutines, ExceptionGroup, asyncio, contextvars ----------------
        BuiltinMethodKind::GenSend => {
            let sent = args.first().copied().unwrap_or(PyVal::NONE);
            coro::gen_send(PyVal::from_obj(rid), sent)
        }
        BuiltinMethodKind::GenThrow => coro::gen_throw(PyVal::from_obj(rid), args),
        BuiltinMethodKind::GenClose => coro::gen_close(PyVal::from_obj(rid)),
        BuiltinMethodKind::GenIter | BuiltinMethodKind::AsyncGenAiter => PyVal::from_obj(rid),
        BuiltinMethodKind::GenNext => coro::gen_send(PyVal::from_obj(rid), PyVal::NONE),
        BuiltinMethodKind::AsyncGenAnext => coro::async_gen_anext(PyVal::from_obj(rid)),
        BuiltinMethodKind::ExcGroupSplit => {
            coro::exc_group_method_split(PyVal::from_obj(rid), args)
        }
        BuiltinMethodKind::ExcGroupSubgroup => {
            coro::exc_group_method_subgroup(PyVal::from_obj(rid), args)
        }
        BuiltinMethodKind::TaskDone => coro::task_done(rid),
        BuiltinMethodKind::TaskResult => coro::task_result(rid),
        BuiltinMethodKind::ContextVarGet => coro::contextvar_get(rid, args),
        BuiltinMethodKind::ContextVarSet => coro::contextvar_set(rid, args),
        BuiltinMethodKind::ContextVarReset => coro::contextvar_reset(rid, args),
        BuiltinMethodKind::ContextRun => coro::context_run(rid, args, kw),
        BuiltinMethodKind::ContextCopy => coro::context_copy(rid),
        BuiltinMethodKind::ContextGet => coro::context_get(rid, args),
        BuiltinMethodKind::ExcWithTraceback => {
            let Some(&tb_v) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "with_traceback() takes exactly one argument (0 given)",
                );
            };
            let recv = PyVal::from_obj(rid);
            ops::py_setattr(recv, "__traceback__", tb_v);
            if ops::has_exc() { PyVal::NONE } else { recv }
        }
        BuiltinMethodKind::ExcAddNote => {
            let Some(&note_v) = args.first() else {
                return crate::heap::raise_msg(
                    "TypeError",
                    "add_note() takes exactly one argument (0 given)",
                );
            };
            let is_str = note_v.as_obj().is_some_and(|nid| {
                crate::arena::with_obj(nid, |o| matches!(o, PyObject::Str(_))).unwrap_or(false)
            });
            if !is_str {
                return crate::heap::raise_msg("TypeError", "note must be a str");
            }
            let existing = crate::arena::with_obj(rid, |o| match o {
                PyObject::Exception(e) => e.notes,
                _ => None,
            })
            .flatten();
            if let Some(notes_list) = existing {
                if let Some(lid) = notes_list.as_obj() {
                    crate::heap::list_push(lid, note_v);
                }
            } else {
                let new_list = crate::heap::make_list(vec![note_v]);
                crate::arena::inc_ref_val(new_list);
                let _ = crate::arena::with_obj_mut(rid, |o| {
                    if let PyObject::Exception(e) = o {
                        e.notes = Some(new_list);
                    }
                });
            }
            PyVal::NONE
        }
        BuiltinMethodKind::FrameClear => {
            let empty = crate::heap::make_dict_empty();
            crate::arena::inc_ref_val(empty);
            let old = crate::arena::with_obj_mut(rid, |o| {
                if let PyObject::Frame(fr) = o {
                    Some(std::mem::replace(&mut fr.locals, empty))
                } else {
                    None
                }
            })
            .flatten();
            if let Some(o) = old {
                crate::heap::dec_ref(o);
            } else {
                crate::heap::dec_ref(empty);
            }
            PyVal::NONE
        }
        _ => PyVal::NONE,
    }
}
