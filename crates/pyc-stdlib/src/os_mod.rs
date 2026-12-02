//! `os`, `posix`, `os.path` (`posixpath`), `pathlib`, `shutil`, and `tempfile`.

use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_rt::fmt;
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_bytes_exact, as_i64, kw_get, make_fn, make_module, make_native_obj, py_bytes_val,
    py_dict_val, py_int_val, py_io_err, py_list_val, py_str_val, py_tuple_val, raise_exc,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn normalize_path(p: &str) -> String {
    if p.is_empty() {
        return ".".to_owned();
    }
    let is_abs = p.starts_with('/');
    let mut stack: Vec<&str> = Vec::new();
    for comp in Path::new(p).components() {
        match comp {
            Component::RootDir => {}
            Component::CurDir => {}
            Component::ParentDir => {
                if stack.last().is_some_and(|&x| x != "..") {
                    stack.pop();
                } else if !is_abs {
                    stack.push("..");
                }
            }
            Component::Normal(s) => {
                if let Some(st) = s.to_str() {
                    stack.push(st);
                }
            }
            Component::Prefix(_) => {}
        }
    }
    if is_abs {
        format!("/{}", stack.join("/"))
    } else if stack.is_empty() {
        ".".to_owned()
    } else {
        stack.join("/")
    }
}

pub(crate) fn build_os_path_module(name: &str) -> PyVal {
    let join_fn = make_fn("join", |args, _| {
        let mut pb = PathBuf::new();
        for &a in args {
            let s = fmt::py_str(a);
            if s.starts_with('/') {
                pb = PathBuf::from(s);
            } else {
                pb.push(s);
            }
        }
        py_str_val(pb.to_string_lossy().into_owned())
    });

    let exists_fn = make_fn("exists", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        PyVal::from_bool(Path::new(&p).exists())
    });

    let isfile_fn = make_fn("isfile", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        PyVal::from_bool(Path::new(&p).is_file())
    });

    let isdir_fn = make_fn("isdir", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        PyVal::from_bool(Path::new(&p).is_dir())
    });

    let isabs_fn = make_fn("isabs", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        PyVal::from_bool(p.starts_with('/'))
    });

    let dirname_fn = make_fn("dirname", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let d = Path::new(&p)
            .parent()
            .map(|x| x.to_string_lossy().into_owned())
            .unwrap_or_default();
        py_str_val(d)
    });

    let basename_fn = make_fn("basename", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if p.ends_with('/') {
            return py_str_val("");
        }
        let b = Path::new(&p)
            .file_name()
            .map(|x| x.to_string_lossy().into_owned())
            .unwrap_or_default();
        py_str_val(b)
    });

    let split_fn = make_fn("split", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if let Some(idx) = p.rfind('/') {
            let head = if idx == 0 {
                "/".to_owned()
            } else {
                p[..idx].trim_end_matches('/').to_owned()
            };
            let head = if head.is_empty() && p.starts_with('/') {
                "/".to_owned()
            } else {
                head
            };
            let tail = p[idx + 1..].to_owned();
            py_tuple_val(vec![py_str_val(head), py_str_val(tail)])
        } else {
            py_tuple_val(vec![py_str_val(""), py_str_val(p)])
        }
    });

    let splitext_fn = make_fn("splitext", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let slash = p.rfind('/').map_or(0, |i| i + 1);
        let fname = &p[slash..];
        if let Some(dot) = fname.rfind('.')
            && dot > 0
        {
            let split_at = slash + dot;
            return py_tuple_val(vec![
                py_str_val(p[..split_at].to_owned()),
                py_str_val(p[split_at..].to_owned()),
            ]);
        }
        py_tuple_val(vec![py_str_val(p), py_str_val("")])
    });

    let abspath_fn = make_fn("abspath", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let full = if p.starts_with('/') {
            p
        } else {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
            cwd.join(p).to_string_lossy().into_owned()
        };
        py_str_val(normalize_path(&full))
    });

    let realpath_fn = make_fn("realpath", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let res = fs::canonicalize(&p)
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| normalize_path(&p));
        py_str_val(res)
    });

    let normpath_fn = make_fn("normpath", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        py_str_val(normalize_path(&p))
    });

    let getsize_fn = make_fn("getsize", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match fs::metadata(&p) {
            Ok(m) => py_int_val(m.len() as i64),
            Err(e) => py_io_err(&e),
        }
    });

    make_module(
        name,
        vec![
            ("join".to_owned(), join_fn),
            ("exists".to_owned(), exists_fn),
            ("isfile".to_owned(), isfile_fn),
            ("isdir".to_owned(), isdir_fn),
            ("isabs".to_owned(), isabs_fn),
            ("dirname".to_owned(), dirname_fn),
            ("basename".to_owned(), basename_fn),
            ("split".to_owned(), split_fn),
            ("splitext".to_owned(), splitext_fn),
            ("abspath".to_owned(), abspath_fn),
            ("realpath".to_owned(), realpath_fn),
            ("normpath".to_owned(), normpath_fn),
            ("getsize".to_owned(), getsize_fn),
            ("sep".to_owned(), py_str_val("/")),
        ],
    )
}

pub(crate) fn build_os_module(name: &str) -> PyVal {
    let path_mod = build_os_path_module("os.path");

    let getcwd_fn = make_fn("getcwd", |_, _| match std::env::current_dir() {
        Ok(p) => py_str_val(p.to_string_lossy().into_owned()),
        Err(e) => py_io_err(&e),
    });
    let chdir_fn = make_fn("chdir", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if let Err(e) = std::env::set_current_dir(&p) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });
    let listdir_fn = make_fn("listdir", |args, _| {
        let p = args
            .first()
            .map_or_else(|| ".".to_owned(), |&v| fmt::py_str(v));
        match fs::read_dir(&p) {
            Ok(rd) => {
                let mut names = Vec::new();
                for ent in rd.flatten() {
                    names.push(py_str_val(ent.file_name().to_string_lossy().into_owned()));
                }
                py_list_val(names)
            }
            Err(e) => py_io_err(&e),
        }
    });
    let mkdir_fn = make_fn("mkdir", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if let Err(e) = fs::create_dir(&p) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });
    let makedirs_fn = make_fn("makedirs", |args, kw| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let exist_ok = kw_get(kw, "exist_ok").is_some_and(ops::py_truthy);
        if !exist_ok && Path::new(&p).exists() {
            return raise_exc("FileExistsError", format!("File exists: '{p}'"));
        }
        if let Err(e) = fs::create_dir_all(&p) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });
    let remove_fn = make_fn("remove", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if let Err(e) = fs::remove_file(&p) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });
    let rmdir_fn = make_fn("rmdir", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if let Err(e) = fs::remove_dir(&p) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });
    let rename_fn = make_fn("rename", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "rename() requires 2 arguments");
        }
        let src = fmt::py_str(args[0]);
        let dst = fmt::py_str(args[1]);
        if let Err(e) = fs::rename(&src, &dst) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });
    let stat_fn = make_fn("stat", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        match fs::metadata(&p) {
            Ok(m) => {
                let sz = py_int_val(m.len() as i64);
                let mode = if m.is_dir() { 0o040755 } else { 0o100644 };
                make_native_obj(
                    "stat_result",
                    vec![
                        ("st_size".to_owned(), sz),
                        ("st_mode".to_owned(), py_int_val(mode)),
                    ],
                )
            }
            Err(e) => py_io_err(&e),
        }
    });
    let getenv_fn = make_fn("getenv", |args, _| {
        let key = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let default = args.get(1).copied().unwrap_or(PyVal::NONE);
        match std::env::var(&key) {
            Ok(v) => py_str_val(v),
            Err(_) => default,
        }
    });
    let getpid_fn = make_fn("getpid", |_, _| py_int_val(i64::from(std::process::id())));
    let cpu_count_fn = make_fn("cpu_count", |_, _| {
        let n = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        py_int_val(n as i64)
    });
    let urandom_fn = make_fn("urandom", |args, _| {
        let n = args.first().and_then(|&v| as_i64(v)).unwrap_or(0).max(0) as usize;
        let mut buf = vec![0u8; n];
        if let Ok(mut f) = fs::File::open("/dev/urandom") {
            let _ = f.read_exact(&mut buf);
        }
        py_bytes_val(buf)
    });
    let walk_fn = make_fn("walk", |args, _| {
        let root = args
            .first()
            .map_or_else(|| ".".to_owned(), |&v| fmt::py_str(v));
        let mut out = Vec::new();
        let mut stack = vec![PathBuf::from(root)];
        while let Some(dir) = stack.pop() {
            let mut dirs = Vec::new();
            let mut files = Vec::new();
            if let Ok(rd) = fs::read_dir(&dir) {
                let mut entries: Vec<_> = rd.flatten().collect();
                entries.sort_by_key(|e| e.file_name());
                for ent in entries {
                    let name_s = ent.file_name().to_string_lossy().into_owned();
                    let p = ent.path();
                    if p.is_dir() {
                        dirs.push(name_s);
                        stack.push(p);
                    } else {
                        files.push(name_s);
                    }
                }
            }
            let tup = py_tuple_val(vec![
                py_str_val(dir.to_string_lossy().into_owned()),
                py_list_val(dirs.into_iter().map(py_str_val).collect()),
                py_list_val(files.into_iter().map(py_str_val).collect()),
            ]);
            out.push(tup);
        }
        py_list_val(out)
    });

    // Build snapshot dict for `os.environ`.
    let env_pairs: Vec<(PyVal, PyVal)> = std::env::vars()
        .map(|(k, v)| (py_str_val(k), py_str_val(v)))
        .collect();
    let environ = py_dict_val(env_pairs);

    make_module(
        name,
        vec![
            ("path".to_owned(), path_mod),
            ("getcwd".to_owned(), getcwd_fn),
            ("chdir".to_owned(), chdir_fn),
            ("listdir".to_owned(), listdir_fn),
            ("mkdir".to_owned(), mkdir_fn),
            ("makedirs".to_owned(), makedirs_fn),
            ("remove".to_owned(), remove_fn),
            ("unlink".to_owned(), remove_fn),
            ("rmdir".to_owned(), rmdir_fn),
            ("rename".to_owned(), rename_fn),
            ("replace".to_owned(), rename_fn),
            ("stat".to_owned(), stat_fn),
            ("getenv".to_owned(), getenv_fn),
            ("environ".to_owned(), environ),
            ("getpid".to_owned(), getpid_fn),
            ("cpu_count".to_owned(), cpu_count_fn),
            ("urandom".to_owned(), urandom_fn),
            ("walk".to_owned(), walk_fn),
            ("name".to_owned(), py_str_val("posix")),
            ("sep".to_owned(), py_str_val("/")),
            ("pathsep".to_owned(), py_str_val(":")),
            ("linesep".to_owned(), py_str_val("\n")),
            ("curdir".to_owned(), py_str_val(".")),
            ("pardir".to_owned(), py_str_val("..")),
        ],
    )
}

fn make_path_obj(pb: PathBuf) -> PyVal {
    let p_str = pb.to_string_lossy().into_owned();
    let p1 = pb.clone();
    let truediv = make_fn("__truediv__", move |args, _| {
        let rhs = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        make_path_obj(p1.join(rhs))
    });
    let p2 = pb.clone();
    let exists = make_fn("exists", move |_, _| PyVal::from_bool(p2.exists()));
    let p3 = pb.clone();
    let is_file = make_fn("is_file", move |_, _| PyVal::from_bool(p3.is_file()));
    let p4 = pb.clone();
    let is_dir = make_fn("is_dir", move |_, _| PyVal::from_bool(p4.is_dir()));
    let p5 = pb.clone();
    let read_text = make_fn("read_text", move |_, _| match fs::read_to_string(&p5) {
        Ok(s) => py_str_val(s),
        Err(e) => py_io_err(&e),
    });
    let p6 = pb.clone();
    let write_text = make_fn("write_text", move |args, _| {
        let s = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let n = s.chars().count() as i64;
        match fs::write(&p6, s) {
            Ok(()) => py_int_val(n),
            Err(e) => py_io_err(&e),
        }
    });
    let p7 = pb.clone();
    let read_bytes = make_fn("read_bytes", move |_, _| match fs::read(&p7) {
        Ok(b) => py_bytes_val(b),
        Err(e) => py_io_err(&e),
    });
    let p8 = pb.clone();
    let write_bytes = make_fn("write_bytes", move |args, _| {
        let Some(b) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "bytes required");
        };
        let n = b.len() as i64;
        match fs::write(&p8, b) {
            Ok(()) => py_int_val(n),
            Err(e) => py_io_err(&e),
        }
    });
    let p9 = pb.clone();
    let mkdir = make_fn("mkdir", move |_, kw| {
        let parents = kw_get(kw, "parents").is_some_and(ops::py_truthy);
        let exist_ok = kw_get(kw, "exist_ok").is_some_and(ops::py_truthy);
        if exist_ok && p9.exists() {
            return PyVal::NONE;
        }
        let r = if parents {
            fs::create_dir_all(&p9)
        } else {
            fs::create_dir(&p9)
        };
        if let Err(e) = r {
            return py_io_err(&e);
        }
        PyVal::NONE
    });
    let p10 = pb.clone();
    let unlink = make_fn("unlink", move |_, _| {
        if let Err(e) = fs::remove_file(&p10) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });
    let p11 = pb.clone();
    let resolve = make_fn("resolve", move |_, _| {
        let c = fs::canonicalize(&p11)
            .unwrap_or_else(|_| PathBuf::from(normalize_path(&p11.to_string_lossy())));
        make_path_obj(c)
    });
    let p12 = pb.clone();
    let iterdir = make_fn("iterdir", move |_, _| match fs::read_dir(&p12) {
        Ok(rd) => {
            let items: Vec<PyVal> = rd.flatten().map(|e| make_path_obj(e.path())).collect();
            py_list_val(items)
        }
        Err(e) => py_io_err(&e),
    });
    let ps1 = p_str.clone();
    let str_fn = make_fn("__str__", move |_, _| py_str_val(ps1.clone()));
    let ps2 = p_str.clone();
    let repr_fn = make_fn("__repr__", move |_, _| {
        py_str_val(format!("PosixPath('{ps2}')"))
    });
    let ps3 = p_str.clone();
    let eq_fn = make_fn("__eq__", move |args, _| {
        let other = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        PyVal::from_bool(ps3 == other)
    });

    let name_s = pb
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem_s = pb
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let suffix_s = pb
        .extension()
        .map(|s| format!(".{}", s.to_string_lossy()))
        .unwrap_or_default();
    let parent_pb = pb
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let parts_v = py_tuple_val(
        pb.components()
            .map(|c| py_str_val(c.as_os_str().to_string_lossy().into_owned()))
            .collect(),
    );

    let p_parent = parent_pb.clone();
    let dyn_ga = make_fn("__getattr__", move |args, _| {
        let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if attr == "parent" {
            return make_path_obj(p_parent.clone());
        }
        raise_exc(
            "AttributeError",
            format!("'PosixPath' object has no attribute '{attr}'"),
        )
    });

    make_native_obj(
        "PosixPath",
        vec![
            ("__truediv__".to_owned(), truediv),
            ("exists".to_owned(), exists),
            ("is_file".to_owned(), is_file),
            ("is_dir".to_owned(), is_dir),
            ("read_text".to_owned(), read_text),
            ("write_text".to_owned(), write_text),
            ("read_bytes".to_owned(), read_bytes),
            ("write_bytes".to_owned(), write_bytes),
            ("mkdir".to_owned(), mkdir),
            ("unlink".to_owned(), unlink),
            ("resolve".to_owned(), resolve),
            ("iterdir".to_owned(), iterdir),
            ("name".to_owned(), py_str_val(name_s)),
            ("stem".to_owned(), py_str_val(stem_s)),
            ("suffix".to_owned(), py_str_val(suffix_s)),
            ("parts".to_owned(), parts_v),
            ("__str__".to_owned(), str_fn),
            ("__repr__".to_owned(), repr_fn),
            ("__eq__".to_owned(), eq_fn),
            ("__getattr__".to_owned(), dyn_ga),
        ],
    )
}

pub(crate) fn build_pathlib_module() -> PyVal {
    let path_ctor = make_fn("Path", |args, _| {
        let mut pb = PathBuf::new();
        if args.is_empty() {
            pb.push(".");
        } else {
            for &a in args {
                pb.push(fmt::py_str(a));
            }
        }
        make_path_obj(pb)
    });
    make_module(
        "pathlib",
        vec![
            ("Path".to_owned(), path_ctor),
            ("PosixPath".to_owned(), path_ctor),
            ("PurePath".to_owned(), path_ctor),
            ("PurePosixPath".to_owned(), path_ctor),
        ],
    )
}

pub(crate) fn build_shutil_module() -> PyVal {
    let copy_fn = make_fn("copy", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "copy() requires src and dst");
        }
        let src = fmt::py_str(args[0]);
        let dst = fmt::py_str(args[1]);
        match fs::copy(&src, &dst) {
            Ok(_) => py_str_val(dst),
            Err(e) => py_io_err(&e),
        }
    });
    let rmtree_fn = make_fn("rmtree", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if let Err(e) = fs::remove_dir_all(&p) {
            return py_io_err(&e);
        }
        PyVal::NONE
    });
    let move_fn = make_fn("move", |args, _| {
        if args.len() < 2 {
            return raise_exc("TypeError", "move() requires src and dst");
        }
        let src = fmt::py_str(args[0]);
        let dst = fmt::py_str(args[1]);
        match fs::rename(&src, &dst) {
            Ok(()) => py_str_val(dst),
            Err(e) => py_io_err(&e),
        }
    });
    make_module(
        "shutil",
        vec![
            ("copy".to_owned(), copy_fn),
            ("copy2".to_owned(), copy_fn),
            ("copyfile".to_owned(), copy_fn),
            ("rmtree".to_owned(), rmtree_fn),
            ("move".to_owned(), move_fn),
        ],
    )
}

pub(crate) fn build_tempfile_module() -> PyVal {
    let gettempdir_fn = make_fn("gettempdir", |_, _| {
        py_str_val(std::env::temp_dir().to_string_lossy().into_owned())
    });
    let mkdtemp_fn = make_fn("mkdtemp", |args, kw| {
        let prefix = kw_get(kw, "prefix")
            .or_else(|| args.get(1).copied())
            .map_or_else(|| "tmp".to_owned(), fmt::py_str);
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}{}_{id}", std::process::id()));
        if let Err(e) = fs::create_dir_all(&dir) {
            return py_io_err(&e);
        }
        py_str_val(dir.to_string_lossy().into_owned())
    });
    let tmpdir_cls = make_fn("TemporaryDirectory", |_, kw| {
        let prefix = kw_get(kw, "prefix").map_or_else(|| "tmp".to_owned(), fmt::py_str);
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}{}_{id}", std::process::id()));
        if let Err(e) = fs::create_dir_all(&dir) {
            return py_io_err(&e);
        }
        let d_str = dir.to_string_lossy().into_owned();
        let d1 = d_str.clone();
        let enter_fn = make_fn("__enter__", move |_, _| py_str_val(d1.clone()));
        let d2 = dir.clone();
        let exit_fn = make_fn("__exit__", move |_, _| {
            let _ = fs::remove_dir_all(&d2);
            PyVal::FALSE
        });
        let d3 = dir;
        let cleanup_fn = make_fn("cleanup", move |_, _| {
            let _ = fs::remove_dir_all(&d3);
            PyVal::NONE
        });
        make_native_obj(
            "TemporaryDirectory",
            vec![
                ("name".to_owned(), py_str_val(d_str)),
                ("__enter__".to_owned(), enter_fn),
                ("__exit__".to_owned(), exit_fn),
                ("cleanup".to_owned(), cleanup_fn),
            ],
        )
    });
    make_module(
        "tempfile",
        vec![
            ("gettempdir".to_owned(), gettempdir_fn),
            ("mkdtemp".to_owned(), mkdtemp_fn),
            ("TemporaryDirectory".to_owned(), tmpdir_cls),
        ],
    )
}

// =========================================================================
// Phase 43 Pure-Safe Windows `ntpath` Module (CPython 3.14 Semantics)
// =========================================================================

fn nt_splitroot(p: &str) -> (&str, &str, &str) {
    let bytes = p.as_bytes();
    let is_sep = |b: u8| b == b'\\' || b == b'/';

    if bytes.len() >= 2 && is_sep(bytes[0]) {
        if is_sep(bytes[1]) {
            if bytes.len() >= 3 && is_sep(bytes[2]) {
                // `///foo` -> ("", "///", "foo") or collapse? Match CPython: starts with 3 seps -> ("", first_sep, rest).
                return ("", &p[..1], &p[1..]);
            }
            // UNC or device path (`\\server\share\rest` or `\\?\C:\rest`).
            let rest = &p[2..];
            let sep1 = rest.find(['\\', '/']);
            let Some(i1) = sep1 else {
                return (p, "", "");
            };
            let after_host = &rest[i1 + 1..];
            if after_host.is_empty() {
                return (p, "", "");
            }
            // Special `\\?\UNC\host\share` handling.
            if (rest[..i1] == *"?" || rest[..i1] == *".")
                && after_host.len() >= 4
                && after_host[..3].eq_ignore_ascii_case("unc")
                && is_sep(after_host.as_bytes()[3])
            {
                let unc_rest = &after_host[4..];
                if let Some(u1) = unc_rest.find(['\\', '/']) {
                    let after_u1 = &unc_rest[u1 + 1..];
                    if let Some(u2) = after_u1.find(['\\', '/']) {
                        let drv_end = 2 + i1 + 1 + 4 + u1 + 1 + u2;
                        return (&p[..drv_end], &p[drv_end..drv_end + 1], &p[drv_end + 1..]);
                    }
                    return (p, "", "");
                }
                return (p, "", "");
            }
            if let Some(i2) = after_host.find(['\\', '/']) {
                let drv_end = 2 + i1 + 1 + i2;
                return (&p[..drv_end], &p[drv_end..drv_end + 1], &p[drv_end + 1..]);
            }
            return (p, "", "");
        }
        return ("", &p[..1], &p[1..]);
    }

    if bytes.len() == 1 && is_sep(bytes[0]) {
        return ("", p, "");
    }

    if bytes.len() >= 2 && bytes[1] == b':' {
        if bytes.len() >= 3 && is_sep(bytes[2]) {
            return (&p[..2], &p[2..3], &p[3..]);
        }
        return (&p[..2], "", &p[2..]);
    }

    ("", "", p)
}

fn nt_splitdrive(p: &str) -> (&str, &str) {
    let (drv, root, tail) = nt_splitroot(p);
    let rest_start = drv.len();
    let _ = (root, tail);
    (drv, &p[rest_start..])
}

fn nt_isabs(p: &str) -> bool {
    let (drv, root, _) = nt_splitroot(p);
    if !root.is_empty() && !drv.is_empty() {
        return true;
    }
    // Pure UNC share (`\\server\share`) is absolute in CPython 3.14.
    let b = drv.as_bytes();
    b.len() >= 2 && (b[0] == b'\\' || b[0] == b'/') && (b[1] == b'\\' || b[1] == b'/')
}

fn nt_split(p: &str) -> (String, String) {
    let (drv, root, tail) = nt_splitroot(p);
    let prefix_len = drv.len() + root.len();
    let mut i = p.len();
    let bytes = p.as_bytes();
    while i > prefix_len && bytes[i - 1] != b'\\' && bytes[i - 1] != b'/' {
        i -= 1;
    }
    let head_raw = &p[..i];
    let tail_out = &p[i..];
    let head = if i > prefix_len {
        let trimmed = head_raw.trim_end_matches(['\\', '/']);
        if trimmed.len() < prefix_len {
            &p[..prefix_len]
        } else {
            trimmed
        }
    } else {
        head_raw
    };
    let _ = tail;
    (head.to_owned(), tail_out.to_owned())
}

fn nt_join(parts: &[String]) -> String {
    let Some(first) = parts.first() else {
        return String::new();
    };
    let (mut result_drive, mut result_path) = {
        let (d, r) = nt_splitdrive(first);
        (d.to_owned(), r.to_owned())
    };
    for p in &parts[1..] {
        let (p_drive, p_path) = nt_splitdrive(p);
        if p_path.starts_with(['\\', '/']) {
            if !p_drive.is_empty() || result_drive.is_empty() {
                result_drive = p_drive.to_owned();
            }
            result_path = p_path.to_owned();
            continue;
        } else if !p_drive.is_empty() && !p_drive.eq_ignore_ascii_case(&result_drive) {
            result_drive = p_drive.to_owned();
            result_path = p_path.to_owned();
            continue;
        } else if !p_drive.is_empty() {
            result_drive = p_drive.to_owned();
        }
        if !result_path.is_empty() && !result_path.ends_with(['\\', '/']) {
            result_path.push('\\');
        }
        result_path.push_str(p_path);
    }
    if !result_path.is_empty()
        && !result_path.starts_with(['\\', '/'])
        && !result_drive.is_empty()
        && !result_drive.ends_with(':')
    {
        return format!("{result_drive}\\{result_path}");
    }
    format!("{result_drive}{result_path}")
}

fn nt_normpath(p: &str) -> String {
    if p.is_empty() {
        return ".".to_owned();
    }
    let replaced = p.replace('/', "\\");
    let (drv, root, tail) = nt_splitroot(&replaced);
    let mut prefix = String::with_capacity(drv.len() + root.len());
    prefix.push_str(drv);
    if !root.is_empty() {
        prefix.push('\\');
    }

    let mut comps: Vec<&str> = Vec::new();
    for seg in tail.split('\\') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if let Some(&last) = comps.last()
                && last != ".."
            {
                comps.pop();
            } else if root.is_empty() {
                comps.push("..");
            }
        } else {
            comps.push(seg);
        }
    }

    if prefix.is_empty() && comps.is_empty() {
        return ".".to_owned();
    }
    let mut out = prefix;
    out.push_str(&comps.join("\\"));
    out
}

fn nt_normcase(p: &str) -> String {
    p.replace('/', "\\").to_lowercase()
}

fn nt_splitext(p: &str) -> (String, String) {
    let sep_idx = p.rfind(['\\', '/']);
    let filename_start = sep_idx.map_or(0, |i| i + 1);
    let dot_idx = p.rfind('.');
    if let Some(d) = dot_idx
        && d > filename_start
    {
        // Ignore leading dots on basename (e.g. `.bashrc` or `..`).
        let fname_prefix = &p[filename_start..d];
        if fname_prefix.bytes().any(|b| b != b'.') {
            return (p[..d].to_owned(), p[d..].to_owned());
        }
    }
    (p.to_owned(), String::new())
}

pub(crate) fn build_ntpath_module() -> PyVal {
    let splitroot_fn = make_fn("splitroot", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let (d, r, t) = nt_splitroot(&p);
        py_tuple_val(vec![
            py_str_val(d.to_owned()),
            py_str_val(r.to_owned()),
            py_str_val(t.to_owned()),
        ])
    });
    let splitdrive_fn = make_fn("splitdrive", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let (d, rest) = nt_splitdrive(&p);
        py_tuple_val(vec![py_str_val(d.to_owned()), py_str_val(rest.to_owned())])
    });
    let split_fn = make_fn("split", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let (h, t) = nt_split(&p);
        py_tuple_val(vec![py_str_val(h), py_str_val(t)])
    });
    let dirname_fn = make_fn("dirname", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        py_str_val(nt_split(&p).0)
    });
    let basename_fn = make_fn("basename", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        py_str_val(nt_split(&p).1)
    });
    let join_fn = make_fn("join", |args, _| {
        let parts: Vec<String> = args.iter().map(|&v| fmt::py_str(v)).collect();
        py_str_val(nt_join(&parts))
    });
    let normpath_fn = make_fn("normpath", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        py_str_val(nt_normpath(&p))
    });
    let normcase_fn = make_fn("normcase", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        py_str_val(nt_normcase(&p))
    });
    let splitext_fn = make_fn("splitext", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        let (root, ext) = nt_splitext(&p);
        py_tuple_val(vec![py_str_val(root), py_str_val(ext)])
    });
    let isabs_fn = make_fn("isabs", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        PyVal::from_bool(nt_isabs(&p))
    });
    let abspath_fn = make_fn("abspath", |args, _| {
        let p = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
        if nt_isabs(&p) {
            py_str_val(nt_normpath(&p))
        } else {
            let cwd = std::env::current_dir()
                .map(|d| d.to_string_lossy().into_owned())
                .unwrap_or_else(|_| "C:\\".to_owned());
            py_str_val(nt_normpath(&nt_join(&[cwd, p])))
        }
    });

    make_module(
        "ntpath",
        vec![
            ("sep".to_owned(), py_str_val("\\")),
            ("altsep".to_owned(), py_str_val("/")),
            ("extsep".to_owned(), py_str_val(".")),
            ("pathsep".to_owned(), py_str_val(";")),
            ("defpath".to_owned(), py_str_val(".;C:\\bin")),
            ("devnull".to_owned(), py_str_val("nul")),
            ("curdir".to_owned(), py_str_val(".")),
            ("pardir".to_owned(), py_str_val("..")),
            ("splitroot".to_owned(), splitroot_fn),
            ("splitdrive".to_owned(), splitdrive_fn),
            ("split".to_owned(), split_fn),
            ("dirname".to_owned(), dirname_fn),
            ("basename".to_owned(), basename_fn),
            ("join".to_owned(), join_fn),
            ("normpath".to_owned(), normpath_fn),
            ("normcase".to_owned(), normcase_fn),
            ("splitext".to_owned(), splitext_fn),
            ("isabs".to_owned(), isabs_fn),
            ("abspath".to_owned(), abspath_fn),
        ],
    )
}
