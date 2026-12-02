//! Phase 9 Core Standard Library (`pyc-stdlib`): pure-safe Rust implementations of essential
//! Python standard library modules plus isolated FFI shims for `zlib` (`libz`) and `ctypes` (`libffi`).

mod archive_mod;
mod asyncio_mod;
mod codecs_mod;
mod collections_mod;
mod ctypes_ffi;
mod data_mod;
mod datetime_mod;
mod importlib_mod;
mod introspect_mod;
mod io_mod;
mod iter_func_mod;
mod mp_futures_mod;
mod os_mod;
mod pickle_logging_mod;
mod re_mod;
mod selectors_mod;
mod sqlite_ffi;
mod ssl_mod;
mod sys_net_mod;
mod typing_inspect_mod;
mod unittest_mod;
mod web_data_mod;
mod web_http_mod;
mod zlib_ffi;

use std::sync::Arc;

use pyc_rt::heap::{NativeFnWrapper, NativePayload, PyObject, with_rt, with_rt_mut};
use pyc_rt::hooks::{
    register_importlib_path_hook, register_open_hook, register_stdlib_import_hook,
};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

/// Registers all `pyc-stdlib` hooks (`import` loader + PEP 451/420 path hook + builtin `open()`) into `pyc-rt`.
pub fn init_stdlib() {
    register_stdlib_import_hook(stdlib_import_hook);
    register_importlib_path_hook(importlib_mod::importlib_path_hook);
    register_open_hook(io_mod::builtin_open);
}

fn stdlib_import_hook(name: &str) -> Option<PyVal> {
    match name {
        "codecs" | "_codecs" => Some(codecs_mod::build_codecs_module(name)),
        "warnings" | "_warnings" => Some(introspect_mod::build_warnings_module(name)),
        "traceback" => Some(introspect_mod::build_traceback_module()),
        "inspect" => Some(introspect_mod::build_inspect_module()),
        "io" | "_io" => Some(io_mod::build_io_module(name)),
        "os" | "posix" => Some(os_mod::build_os_module(name)),
        "os.path" | "posixpath" => Some(os_mod::build_os_path_module(name)),
        "ntpath" => Some(os_mod::build_ntpath_module()),
        "pathlib" => Some(os_mod::build_pathlib_module()),
        "shutil" => Some(os_mod::build_shutil_module()),
        "tempfile" => Some(os_mod::build_tempfile_module()),
        "collections" | "_collections" => Some(collections_mod::build_collections_module(name)),
        "itertools" | "_itertools" => Some(iter_func_mod::build_itertools_module(name)),
        "functools" | "_functools" => Some(iter_func_mod::build_functools_module(name)),
        "operator" | "_operator" => Some(iter_func_mod::build_operator_module(name)),
        "bisect" | "_bisect" => Some(iter_func_mod::build_bisect_module(name)),
        "heapq" | "_heapq" => Some(iter_func_mod::build_heapq_module(name)),
        "json" | "_json" => Some(data_mod::build_json_module(name)),
        "struct" | "_struct" => Some(data_mod::build_struct_module(name)),
        "base64" => Some(data_mod::build_base64_module()),
        "hashlib" | "_hashlib" => Some(data_mod::build_hashlib_module(name)),
        "random" | "_random" => Some(data_mod::build_random_module(name)),
        "csv" => Some(data_mod::build_csv_module()),
        "string" => Some(data_mod::build_string_module()),
        "copy" => Some(data_mod::build_copy_module()),
        "fractions" => Some(data_mod::build_fractions_module()),
        "enum" => Some(typing_inspect_mod::build_enum_module()),
        "dataclasses" => Some(typing_inspect_mod::build_dataclasses_module()),
        "abc" => Some(typing_inspect_mod::build_abc_module()),
        "typing" => Some(typing_inspect_mod::build_typing_module()),
        "datetime" => Some(datetime_mod::build_datetime_module(name)),
        "zoneinfo" | "_zoneinfo" => Some(datetime_mod::build_zoneinfo_module(name)),
        "calendar" => Some(datetime_mod::build_calendar_module()),
        "gzip" => Some(archive_mod::build_gzip_module()),
        "bz2" => Some(archive_mod::build_bz2_module(name)),
        "lzma" | "_lzma" => Some(archive_mod::build_lzma_module(name)),
        "compression" => Some(archive_mod::build_compression_pkg_module()),
        "compression.zstd" | "zstd" => Some(archive_mod::build_zstd_module(name)),
        "zipfile" => Some(archive_mod::build_zipfile_module()),
        "tarfile" => Some(archive_mod::build_tarfile_module()),
        "pickle" | "_pickle" => Some(pickle_logging_mod::build_pickle_module(name)),
        "logging" => Some(pickle_logging_mod::build_logging_module()),
        "decimal" => Some(pickle_logging_mod::build_decimal_module(name)),
        "sqlite3" => Some(sqlite_ffi::build_sqlite3_module(name)),
        "re" | "_sre" => Some(re_mod::build_re_module(name)),
        "socket" | "_socket" => Some(sys_net_mod::build_socket_module(name)),
        "select" => Some(selectors_mod::build_select_module()),
        "selectors" => Some(selectors_mod::build_selectors_module()),
        "ssl" | "_ssl" => Some(ssl_mod::build_ssl_module(name)),
        "asyncio" => Some(asyncio_mod::build_asyncio_module()),
        "asyncio.subprocess" => Some(asyncio_mod::build_asyncio_subprocess_module()),
        "concurrent" => Some(mp_futures_mod::build_concurrent_pkg_module()),
        "concurrent.futures" => Some(mp_futures_mod::build_concurrent_futures_module()),
        "multiprocessing" => Some(mp_futures_mod::build_multiprocessing_module()),
        "multiprocessing.shared_memory" => Some(mp_futures_mod::build_shared_memory_module()),
        "subprocess" => Some(sys_net_mod::build_subprocess_module()),
        "errno" => Some(sys_net_mod::build_errno_module()),
        "platform" => Some(sys_net_mod::build_platform_module()),
        "argparse" => Some(sys_net_mod::build_argparse_module()),
        "unittest" => Some(unittest_mod::build_unittest_module()),
        "unittest.mock" => Some(unittest_mod::build_unittest_mock_module()),
        "http" => Some(web_http_mod::build_http_module()),
        "http.client" => Some(web_http_mod::build_http_client_module()),
        "http.server" => Some(web_http_mod::build_http_server_module()),
        "urllib" => Some(web_http_mod::build_urllib_pkg_module()),
        "urllib.parse" => Some(web_http_mod::build_urllib_parse_module()),
        "urllib.error" => Some(web_http_mod::build_urllib_error_module()),
        "urllib.request" => Some(web_http_mod::build_urllib_request_module()),
        "email" => Some(web_data_mod::build_email_module()),
        "email.message" => Some(web_data_mod::build_email_message_module()),
        "email.parser" => Some(web_data_mod::build_email_parser_module()),
        "email.policy" => Some(web_data_mod::build_email_policy_module()),
        "email.utils" => Some(web_data_mod::build_email_utils_module()),
        "xml" | "xml.etree" => Some(web_data_mod::build_xml_pkg_module(name)),
        "xml.etree.ElementTree" => Some(web_data_mod::build_xml_etree_module()),
        "html" => Some(web_data_mod::build_html_module()),
        "html.parser" => Some(web_data_mod::build_html_parser_module()),
        "html.entities" => Some(web_data_mod::build_html_entities_module()),
        "ipaddress" => Some(web_data_mod::build_ipaddress_module()),
        "uuid" => Some(web_data_mod::build_uuid_module()),
        "secrets" => Some(web_data_mod::build_secrets_module()),
        "hmac" => Some(web_data_mod::build_hmac_module()),
        "types" => Some(importlib_mod::build_types_module()),
        "zipimport" => Some(importlib_mod::build_zipimport_module()),
        "importlib" => Some(importlib_mod::build_importlib_module()),
        "importlib.machinery" => Some(importlib_mod::build_importlib_machinery_module()),
        "importlib.util" => Some(importlib_mod::build_importlib_util_module()),
        "importlib.abc" => Some(importlib_mod::build_importlib_abc_module()),
        "importlib.resources" => Some(importlib_mod::build_importlib_resources_module()),
        "importlib.metadata" => Some(importlib_mod::build_importlib_metadata_module()),
        "zlib" => Some(zlib_ffi::build_zlib_module()),
        "ctypes" | "_ctypes" => Some(ctypes_ffi::build_ctypes_module(name)),
        "pyc_dlpack" => Some(build_pyc_dlpack_module()),
        _ => None,
    }
}

// =========================================================================
// Shared Ergonomic Builders for Stdlib Modules
// =========================================================================

pub(crate) fn make_fn<F>(name: &str, f: F) -> PyVal
where
    F: Fn(&[PyVal], &[(String, PyVal)]) -> PyVal + Send + Sync + 'static,
{
    with_rt_mut(|rt| {
        rt.alloc(PyObject::NativeFn {
            name: name.to_owned(),
            func: NativeFnWrapper(Arc::new(f)),
        })
    })
}

pub(crate) fn make_module(name: &str, mut attrs: Vec<(String, PyVal)>) -> PyVal {
    with_rt_mut(|rt| {
        let name_val = rt.make_str(name);
        if !attrs.iter().any(|(k, _)| k == "__name__") {
            attrs.insert(0, ("__name__".to_owned(), name_val));
        }
        rt.alloc(PyObject::Module {
            name: name.to_owned(),
            attrs: pyc_rt::OrderedAttrMap::from_vec(attrs),
        })
    })
}

fn build_pyc_dlpack_module() -> PyVal {
    let from_dlpack = make_fn("from_dlpack", pyc_rt::dlpack::py_from_dlpack);
    let tensor_fn = make_fn("tensor", pyc_rt::dlpack::py_make_tensor);
    let to_dlpack = make_fn("to_dlpack", pyc_rt::dlpack::py_to_dlpack);
    let fused_count = make_fn("fused_eval_count", |_, _| {
        pyc_rt::heap::make_int(pyc_rt::buffer_ops::fused_nd_eval_count() as i64)
    });
    let reset_fused = make_fn("reset_fused_eval_count", |_, _| {
        pyc_rt::buffer_ops::reset_fused_nd_eval_count();
        PyVal::NONE
    });
    make_module(
        "pyc_dlpack",
        vec![
            ("from_dlpack".to_owned(), from_dlpack),
            ("tensor".to_owned(), tensor_fn),
            ("to_dlpack".to_owned(), to_dlpack),
            ("fused_eval_count".to_owned(), fused_count),
            ("reset_fused_eval_count".to_owned(), reset_fused),
            (
                "K_DL_CPU".to_owned(),
                pyc_rt::heap::make_int(i64::from(pyc_rt::dlpack::K_DL_CPU)),
            ),
        ],
    )
}

pub(crate) fn make_native_obj(type_name: &str, attrs: Vec<(String, PyVal)>) -> PyVal {
    with_rt_mut(|rt| {
        rt.alloc(PyObject::NativeObj {
            type_name: type_name.to_owned(),
            attrs,
            payload: NativePayload(Arc::new(())),
        })
    })
}

pub(crate) fn make_native_obj_with<T: Send + Sync + 'static>(
    type_name: &str,
    attrs: Vec<(String, PyVal)>,
    payload: T,
) -> PyVal {
    with_rt_mut(|rt| {
        rt.alloc(PyObject::NativeObj {
            type_name: type_name.to_owned(),
            attrs,
            payload: NativePayload(Arc::new(payload)),
        })
    })
}

pub(crate) fn extract_payload<T: Send + Sync + 'static>(v: PyVal) -> Option<Arc<T>> {
    with_rt(|_rt| {
        let id = v.as_obj()?;
        (pyc_rt::arena::with_obj(id, |__o| match __o {
            PyObject::NativeObj { payload, .. } => Arc::clone(&payload.0).downcast::<T>().ok(),
            _ => None,
        }))
        .flatten()
    })
}

/// RAII reference-counted holder for borrowed `PyVal` values captured across calls.
pub(crate) struct KeepVal(pub(crate) PyVal);

impl KeepVal {
    #[inline]
    pub(crate) fn new(v: PyVal) -> Self {
        pyc_rt::heap::inc_ref(v);
        Self(v)
    }

    #[inline]
    pub(crate) fn val(&self) -> PyVal {
        self.0
    }
}

impl Clone for KeepVal {
    #[inline]
    fn clone(&self) -> Self {
        pyc_rt::heap::inc_ref(self.0);
        Self(self.0)
    }
}

impl Drop for KeepVal {
    #[inline]
    fn drop(&mut self) {
        pyc_rt::heap::dec_ref(self.0);
    }
}

pub(crate) fn py_str_val(s: impl Into<String>) -> PyVal {
    pyc_rt::heap::make_str(s)
}

pub(crate) fn py_bytes_val(b: Vec<u8>) -> PyVal {
    pyc_rt::heap::alloc(PyObject::Bytes(b))
}

pub(crate) fn py_int_val(n: i64) -> PyVal {
    pyc_rt::heap::make_int(n)
}

pub(crate) fn py_list_val(xs: Vec<PyVal>) -> PyVal {
    pyc_rt::heap::make_list(xs)
}

pub(crate) fn py_tuple_val(xs: Vec<PyVal>) -> PyVal {
    pyc_rt::heap::alloc(PyObject::Tuple(xs))
}

pub(crate) fn py_dict_val(pairs: Vec<(PyVal, PyVal)>) -> PyVal {
    pyc_rt::dict_storage::alloc_dict_from_pairs(pairs)
}

pub(crate) fn raise_exc(kind: &str, msg: impl Into<String>) -> PyVal {
    pyc_rt::heap::raise_msg(kind, msg)
}

/// Ensures a stdlib exception class `name` inheriting from `base_name` exists in `rt.exc_classes`
/// (without polluting `builtins`) and returns its class `PyVal`.
pub(crate) fn ensure_exc_subclass(name: &str, base_name: &str) -> PyVal {
    with_rt_mut(|rt| {
        if let Some(&existing) = rt.exc_classes.get(name) {
            return existing;
        }
        let base = rt
            .exc_classes
            .get(base_name)
            .copied()
            .or_else(|| rt.exc_classes.get("Exception").copied())
            .unwrap_or(PyVal::NONE);
        let type_cls = rt.builtins.get("type").copied().unwrap_or(PyVal::NONE);
        let base_mro = rt.class_mro(base);
        let cls = rt.alloc(PyObject::Class(pyc_rt::heap::PyClass {
            name: name.to_owned(),
            qualname: name.to_owned(),
            doc: None,
            bases: vec![base],
            mro: Vec::new(),
            metaclass: type_cls,
            slots: None,
            has_dict: true,
            attrs: pyc_rt::OrderedAttrMap::new(),
            builtin_type: Some(pyc_rt::heap::BuiltinType::Exception),
            is_exception: true,
        }));
        let mut mro = vec![cls];
        mro.extend(base_mro);
        if let Some(cid) = cls.as_obj() {
            let _ = pyc_rt::arena::with_obj_mut(cid, |o| {
                if let PyObject::Class(c) = o {
                    c.mro = mro;
                }
            });
        }
        rt.exc_classes.insert(name.to_owned(), cls);
        cls
    })
}

/// Instantiates an exception object of registered class `kind` without setting thread `pending_exc`.
pub(crate) fn make_exc_instance(kind: &str, msg: impl Into<String>) -> PyVal {
    let msg_s = msg.into();
    with_rt_mut(|rt| {
        let cls = rt
            .exc_classes
            .get(kind)
            .copied()
            .or_else(|| rt.exc_classes.get("Exception").copied())
            .unwrap_or(PyVal::NONE);
        let args = if msg_s.is_empty() {
            Vec::new()
        } else {
            vec![rt.make_str(&msg_s)]
        };
        rt.alloc(PyObject::Exception(pyc_rt::heap::PyException::new(
            cls,
            kind.to_owned(),
            args,
            None,
        )))
    })
}

pub(crate) fn as_str_exact(v: PyVal) -> Option<String> {
    with_rt(|_rt| {
        v.as_obj().and_then(|id| {
            (pyc_rt::arena::with_obj(id, |__o| match __o {
                PyObject::Str(s) => Some(s.to_owned_string()),
                _ => None,
            }))
            .flatten()
        })
    })
}

pub(crate) fn as_bytes_exact(v: PyVal) -> Option<Vec<u8>> {
    with_rt(|_rt| {
        v.as_obj().and_then(|id| {
            (pyc_rt::arena::with_obj(id, |__o| match __o {
                PyObject::Bytes(b) => Some(b.clone()),
                _ => None,
            }))
            .flatten()
        })
    })
}

pub(crate) fn as_i64(v: PyVal) -> Option<i64> {
    pyc_rt::heap::as_i64(v)
}

pub(crate) fn as_f64(v: PyVal) -> Option<f64> {
    pyc_rt::heap::as_f64(v)
}

pub(crate) fn kw_get(kw: &[(String, PyVal)], name: &str) -> Option<PyVal> {
    kw.iter().find(|(k, _)| k == name).map(|(_, v)| *v)
}

#[inline]
pub(crate) fn pin(v: PyVal) -> PyVal {
    pyc_rt::heap::inc_ref(v);
    v
}

pub(crate) fn py_io_err(err: &std::io::Error) -> PyVal {
    let kind = match err.kind() {
        std::io::ErrorKind::NotFound => "FileNotFoundError",
        std::io::ErrorKind::PermissionDenied => "PermissionError",
        std::io::ErrorKind::IsADirectory => "IsADirectoryError",
        std::io::ErrorKind::TimedOut => "TimeoutError",
        std::io::ErrorKind::BrokenPipe => "BrokenPipeError",
        std::io::ErrorKind::ConnectionRefused
        | std::io::ErrorKind::ConnectionReset
        | std::io::ErrorKind::ConnectionAborted => "ConnectionError",
        _ => "OSError",
    };
    raise_exc(kind, err.to_string())
}

pub(crate) fn make_iter_obj<F>(name: &str, next_fn: F) -> PyVal
where
    F: Fn() -> PyVal + Send + Sync + 'static,
{
    let next_val = make_fn("__next__", move |_, _| next_fn());
    let obj_holder: Arc<std::sync::Mutex<Option<PyVal>>> = Arc::new(std::sync::Mutex::new(None));
    let holder_c = Arc::clone(&obj_holder);
    let iter_val = make_fn("__iter__", move |_, _| {
        holder_c.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });
    let obj = make_native_obj(
        name,
        vec![
            ("__iter__".to_owned(), iter_val),
            ("__next__".to_owned(), next_val),
        ],
    );
    if let Ok(mut g) = obj_holder.lock() {
        *g = Some(obj);
    }
    obj
}

pub(crate) fn collect_seq(v: PyVal) -> Vec<PyVal> {
    ops::collect_iterable(v)
}

pub(crate) fn py_not_implemented() -> PyVal {
    with_rt(|rt| rt.not_implemented)
}

pub(crate) fn is_stop_iteration_exc() -> bool {
    if !ops::has_exc() {
        return false;
    }
    let exc = ops::get_exc();
    exc.as_obj()
        .and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::Exception(e) => e.type_name == "StopIteration",
                _ => false,
            })
        })
        .unwrap_or(false)
}

pub(crate) fn py_type_name(v: PyVal) -> String {
    let cls = with_rt(|rt| rt.type_of(v));
    cls.as_obj()
        .and_then(|id| {
            pyc_rt::arena::with_obj(id, |o| match o {
                PyObject::Class(c) => Some(c.name.clone()),
                _ => None,
            })
            .flatten()
        })
        .unwrap_or_else(|| "object".to_owned())
}
