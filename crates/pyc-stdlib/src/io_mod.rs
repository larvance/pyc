//! `io` / `_io` and built-in `open()` — real OS file handles, `StringIO`, and `BytesIO`.

use std::fs::{File, OpenOptions};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::sync::{Arc, Mutex};

use pyc_rt::fmt;
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_bytes_exact, as_i64, as_str_exact, kw_get, make_fn, make_module, make_native_obj,
    py_bytes_val, py_int_val, py_io_err, py_list_val, py_str_val, raise_exc,
};

enum FileInner {
    Os(File),
    Mem(Cursor<Vec<u8>>),
    Closed,
}

struct FileHandleState {
    inner: FileInner,
    binary: bool,
    name: String,
    mode: String,
}

impl FileHandleState {
    fn read_bytes(&mut self, size: Option<i64>) -> Result<Vec<u8>, std::io::Error> {
        let mut buf = Vec::new();
        match &mut self.inner {
            FileInner::Closed => {
                return Err(std::io::Error::other("I/O operation on closed file."));
            }
            FileInner::Os(f) => match size {
                Some(n) if n >= 0 => {
                    let mut take = f.take(n as u64);
                    take.read_to_end(&mut buf)?;
                }
                _ => {
                    f.read_to_end(&mut buf)?;
                }
            },
            FileInner::Mem(c) => match size {
                Some(n) if n >= 0 => {
                    let mut take = c.take(n as u64);
                    take.read_to_end(&mut buf)?;
                }
                _ => {
                    c.read_to_end(&mut buf)?;
                }
            },
        }
        Ok(buf)
    }

    fn read_line_bytes(&mut self) -> Result<Vec<u8>, std::io::Error> {
        let mut line = Vec::new();
        let mut byte = [0u8; 1];
        loop {
            let n = match &mut self.inner {
                FileInner::Closed => {
                    return Err(std::io::Error::other("I/O operation on closed file."));
                }
                FileInner::Os(f) => f.read(&mut byte)?,
                FileInner::Mem(c) => c.read(&mut byte)?,
            };
            if n == 0 {
                break;
            }
            line.push(byte[0]);
            if byte[0] == b'\n' {
                break;
            }
        }
        Ok(line)
    }

    fn write_bytes(&mut self, data: &[u8]) -> Result<usize, std::io::Error> {
        match &mut self.inner {
            FileInner::Closed => Err(std::io::Error::other("I/O operation on closed file.")),
            FileInner::Os(f) => {
                f.write_all(data)?;
                Ok(data.len())
            }
            FileInner::Mem(c) => {
                c.write_all(data)?;
                Ok(data.len())
            }
        }
    }

    fn seek_pos(&mut self, offset: i64, whence: i64) -> Result<u64, std::io::Error> {
        let from = match whence {
            0 => SeekFrom::Start(offset.max(0) as u64),
            1 => SeekFrom::Current(offset),
            2 => SeekFrom::End(offset),
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "invalid whence value",
                ));
            }
        };
        match &mut self.inner {
            FileInner::Closed => Err(std::io::Error::other("I/O operation on closed file.")),
            FileInner::Os(f) => f.seek(from),
            FileInner::Mem(c) => c.seek(from),
        }
    }

    fn tell_pos(&mut self) -> Result<u64, std::io::Error> {
        match &mut self.inner {
            FileInner::Closed => Err(std::io::Error::other("I/O operation on closed file.")),
            FileInner::Os(f) => f.stream_position(),
            FileInner::Mem(c) => Ok(c.position()),
        }
    }

    fn flush_inner(&mut self) -> Result<(), std::io::Error> {
        match &mut self.inner {
            FileInner::Closed => Err(std::io::Error::other("I/O operation on closed file.")),
            FileInner::Os(f) => f.flush(),
            FileInner::Mem(_) => Ok(()),
        }
    }
}

fn wrap_file_object(type_name: &str, state: Arc<Mutex<FileHandleState>>) -> PyVal {
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let s_read = Arc::clone(&state);
    let read_fn = make_fn("read", move |args, _| {
        let sz = args
            .first()
            .and_then(|&v| if v.is_none() { None } else { as_i64(v) });
        let Ok(mut st) = s_read.lock() else {
            return raise_exc("RuntimeError", "file lock poisoned");
        };
        match st.read_bytes(sz) {
            Ok(bytes) => {
                if st.binary {
                    py_bytes_val(bytes)
                } else {
                    py_str_val(String::from_utf8_lossy(&bytes).into_owned())
                }
            }
            Err(e) => {
                if matches!(st.inner, FileInner::Closed) {
                    raise_exc("ValueError", e.to_string())
                } else {
                    py_io_err(&e)
                }
            }
        }
    });

    let s_rl = Arc::clone(&state);
    let readline_fn = make_fn("readline", move |_, _| {
        let Ok(mut st) = s_rl.lock() else {
            return raise_exc("RuntimeError", "file lock poisoned");
        };
        match st.read_line_bytes() {
            Ok(bytes) => {
                if st.binary {
                    py_bytes_val(bytes)
                } else {
                    py_str_val(String::from_utf8_lossy(&bytes).into_owned())
                }
            }
            Err(e) => py_io_err(&e),
        }
    });

    let s_rls = Arc::clone(&state);
    let readlines_fn = make_fn("readlines", move |_, _| {
        let Ok(mut st) = s_rls.lock() else {
            return raise_exc("RuntimeError", "file lock poisoned");
        };
        let mut lines = Vec::new();
        loop {
            match st.read_line_bytes() {
                Ok(b) if b.is_empty() => break,
                Ok(b) => {
                    if st.binary {
                        lines.push(py_bytes_val(b));
                    } else {
                        lines.push(py_str_val(String::from_utf8_lossy(&b).into_owned()));
                    }
                }
                Err(e) => return py_io_err(&e),
            }
        }
        py_list_val(lines)
    });

    let s_wr = Arc::clone(&state);
    let write_fn = make_fn("write", move |args, _| {
        let Some(&val) = args.first() else {
            return raise_exc("TypeError", "write() takes exactly 1 argument");
        };
        let Ok(mut st) = s_wr.lock() else {
            return raise_exc("RuntimeError", "file lock poisoned");
        };
        let (bytes, count) = if st.binary {
            let Some(b) = as_bytes_exact(val) else {
                return raise_exc("TypeError", "a bytes-like object is required, not 'str'");
            };
            let n = b.len();
            (b, n)
        } else {
            let Some(s) = as_str_exact(val) else {
                return raise_exc("TypeError", "write() argument must be str");
            };
            let n = s.chars().count();
            (s.into_bytes(), n)
        };
        match st.write_bytes(&bytes) {
            Ok(_) => py_int_val(count as i64),
            Err(e) => py_io_err(&e),
        }
    });

    let s_wls = Arc::clone(&state);
    let writelines_fn = make_fn("writelines", move |args, _| {
        let Some(&it) = args.first() else {
            return raise_exc("TypeError", "writelines() takes 1 argument");
        };
        let items = ops::collect_iterable(it);
        if ops::has_exc() {
            return PyVal::NONE;
        }
        let Ok(mut st) = s_wls.lock() else {
            return raise_exc("RuntimeError", "file lock poisoned");
        };
        for item in items {
            let data = if st.binary {
                match as_bytes_exact(item) {
                    Some(b) => b,
                    None => return raise_exc("TypeError", "bytes required"),
                }
            } else {
                fmt::py_str(item).into_bytes()
            };
            if let Err(e) = st.write_bytes(&data) {
                return py_io_err(&e);
            }
        }
        PyVal::NONE
    });

    let s_seek = Arc::clone(&state);
    let seek_fn = make_fn("seek", move |args, _| {
        let off = args.first().and_then(|&v| as_i64(v)).unwrap_or(0);
        let whence = args.get(1).and_then(|&v| as_i64(v)).unwrap_or(0);
        let Ok(mut st) = s_seek.lock() else {
            return raise_exc("RuntimeError", "file lock poisoned");
        };
        match st.seek_pos(off, whence) {
            Ok(pos) => py_int_val(pos as i64),
            Err(e) => py_io_err(&e),
        }
    });

    let s_tell = Arc::clone(&state);
    let tell_fn = make_fn("tell", move |_, _| {
        let Ok(mut st) = s_tell.lock() else {
            return raise_exc("RuntimeError", "file lock poisoned");
        };
        match st.tell_pos() {
            Ok(pos) => py_int_val(pos as i64),
            Err(e) => py_io_err(&e),
        }
    });

    let s_flush = Arc::clone(&state);
    let flush_fn = make_fn("flush", move |_, _| {
        let Ok(mut st) = s_flush.lock() else {
            return PyVal::NONE;
        };
        if let Err(e) = st.flush_inner() {
            return py_io_err(&e);
        }
        PyVal::NONE
    });

    let s_close = Arc::clone(&state);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut st) = s_close.lock() {
            st.inner = FileInner::Closed;
        }
        PyVal::NONE
    });

    let s_gv = Arc::clone(&state);
    let getvalue_fn = make_fn("getvalue", move |_, _| {
        let Ok(st) = s_gv.lock() else {
            return PyVal::NONE;
        };
        if let FileInner::Mem(c) = &st.inner {
            let data = c.get_ref().clone();
            if st.binary {
                py_bytes_val(data)
            } else {
                py_str_val(String::from_utf8_lossy(&data).into_owned())
            }
        } else {
            raise_exc("AttributeError", "file object has no attribute 'getvalue'")
        }
    });

    let s_enter = Arc::clone(&self_ref);
    let enter_fn = make_fn("__enter__", move |_, _| {
        s_enter.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let s_exit = Arc::clone(&state);
    let exit_fn = make_fn("__exit__", move |_, _| {
        if let Ok(mut st) = s_exit.lock() {
            st.inner = FileInner::Closed;
        }
        PyVal::FALSE
    });

    let s_iter = Arc::clone(&self_ref);
    let iter_fn = make_fn("__iter__", move |_, _| {
        s_iter.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let s_next = Arc::clone(&state);
    let next_fn = make_fn("__next__", move |_, _| {
        let Ok(mut st) = s_next.lock() else {
            return raise_exc("StopIteration", "");
        };
        match st.read_line_bytes() {
            Ok(b) if b.is_empty() => raise_exc("StopIteration", ""),
            Ok(b) => {
                if st.binary {
                    py_bytes_val(b)
                } else {
                    py_str_val(String::from_utf8_lossy(&b).into_owned())
                }
            }
            Err(e) => py_io_err(&e),
        }
    });

    let s_ga = Arc::clone(&state);
    let dyn_getattr = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let Ok(st) = s_ga.lock() else {
            return raise_exc("AttributeError", attr);
        };
        match attr.as_str() {
            "closed" => PyVal::from_bool(matches!(st.inner, FileInner::Closed)),
            "name" => py_str_val(st.name.clone()),
            "mode" => py_str_val(st.mode.clone()),
            _ => raise_exc(
                "AttributeError",
                format!("file object has no attribute '{attr}'"),
            ),
        }
    });

    let obj = make_native_obj(
        type_name,
        vec![
            ("read".to_owned(), read_fn),
            ("readline".to_owned(), readline_fn),
            ("readlines".to_owned(), readlines_fn),
            ("write".to_owned(), write_fn),
            ("writelines".to_owned(), writelines_fn),
            ("seek".to_owned(), seek_fn),
            ("tell".to_owned(), tell_fn),
            ("flush".to_owned(), flush_fn),
            ("close".to_owned(), close_fn),
            ("getvalue".to_owned(), getvalue_fn),
            ("__enter__".to_owned(), enter_fn),
            ("__exit__".to_owned(), exit_fn),
            ("__iter__".to_owned(), iter_fn),
            ("__next__".to_owned(), next_fn),
            ("__getattr__".to_owned(), dyn_getattr),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

/// Built-in Python `open(file, mode='r', ...)`.
pub(crate) fn builtin_open(args: &[PyVal], kw: &[(String, PyVal)]) -> PyVal {
    let Some(&file_arg) = args.first() else {
        return raise_exc("TypeError", "open() missing required argument 'file'");
    };
    let path = fmt::py_str(file_arg);
    let mode = args
        .get(1)
        .copied()
        .or_else(|| kw_get(kw, "mode"))
        .map_or_else(|| "r".to_owned(), fmt::py_str);

    let binary = mode.contains('b');
    let plus = mode.contains('+');
    let mut opts = OpenOptions::new();
    if mode.contains('r') {
        opts.read(true);
        if plus {
            opts.write(true);
        }
    } else if mode.contains('w') {
        opts.write(true).create(true).truncate(true);
        if plus {
            opts.read(true);
        }
    } else if mode.contains('a') {
        opts.append(true).create(true);
        if plus {
            opts.read(true);
        }
    } else if mode.contains('x') {
        opts.write(true).create_new(true);
        if plus {
            opts.read(true);
        }
    } else {
        return raise_exc("ValueError", format!("invalid mode: '{mode}'"));
    }

    match opts.open(&path) {
        Ok(file) => {
            let st = Arc::new(Mutex::new(FileHandleState {
                inner: FileInner::Os(file),
                binary,
                name: path,
                mode,
            }));
            let tname = if binary {
                "BufferedReader"
            } else {
                "TextIOWrapper"
            };
            wrap_file_object(tname, st)
        }
        Err(e) => py_io_err(&e),
    }
}

pub(crate) fn build_io_module(name: &str) -> PyVal {
    let open_fn = make_fn("open", builtin_open);
    let string_io = make_fn("StringIO", |args, _| {
        let init = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let st = Arc::new(Mutex::new(FileHandleState {
            inner: FileInner::Mem(Cursor::new(init.into_bytes())),
            binary: false,
            name: "<StringIO>".to_owned(),
            mode: "r+".to_owned(),
        }));
        wrap_file_object("StringIO", st)
    });
    let bytes_io = make_fn("BytesIO", |args, _| {
        let init = args
            .first()
            .and_then(|&v| as_bytes_exact(v))
            .unwrap_or_default();
        let st = Arc::new(Mutex::new(FileHandleState {
            inner: FileInner::Mem(Cursor::new(init)),
            binary: true,
            name: "<BytesIO>".to_owned(),
            mode: "r+b".to_owned(),
        }));
        wrap_file_object("BytesIO", st)
    });

    make_module(
        name,
        vec![
            ("open".to_owned(), open_fn),
            ("StringIO".to_owned(), string_io),
            ("BytesIO".to_owned(), bytes_io),
            ("SEEK_SET".to_owned(), py_int_val(0)),
            ("SEEK_CUR".to_owned(), py_int_val(1)),
            ("SEEK_END".to_owned(), py_int_val(2)),
            ("DEFAULT_BUFFER_SIZE".to_owned(), py_int_val(8192)),
        ],
    )
}
