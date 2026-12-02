//! Built-in core modules hosted inside `pyc-rt` (`math`, `sys`, `time`, `functools`, `gc`, etc.).

#[allow(unused_imports)]
use super::*;

/// Imports a built-in core module hosted inside `pyc-rt`.
pub fn try_import_core_module(name: &str) -> Option<PyVal> {
    with_rt_mut(|rt| {
        if let Some(&cached) = rt.modules.get(name) {
            return Some(cached);
        }
        let m = match name {
            "math" => {
                let attrs = vec![
                    ("pi".to_owned(), PyVal::from_float(std::f64::consts::PI)),
                    ("e".to_owned(), PyVal::from_float(std::f64::consts::E)),
                    ("tau".to_owned(), PyVal::from_float(std::f64::consts::TAU)),
                    ("inf".to_owned(), PyVal::from_float(f64::INFINITY)),
                    ("nan".to_owned(), PyVal::from_float(f64::NAN)),
                    (
                        "sqrt".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathSqrt)),
                    ),
                    (
                        "sin".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathSin)),
                    ),
                    (
                        "cos".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathCos)),
                    ),
                    (
                        "tan".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathTan)),
                    ),
                    (
                        "floor".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathFloor)),
                    ),
                    (
                        "ceil".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathCeil)),
                    ),
                    (
                        "fabs".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathFabs)),
                    ),
                    (
                        "log".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathLog)),
                    ),
                    (
                        "log2".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathLog2)),
                    ),
                    (
                        "log10".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathLog10)),
                    ),
                    (
                        "exp".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathExp)),
                    ),
                    (
                        "pow".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathPow)),
                    ),
                    (
                        "hypot".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathHypot)),
                    ),
                    (
                        "fma".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathFma)),
                    ),
                    (
                        "gcd".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathGcd)),
                    ),
                    (
                        "factorial".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathFactorial)),
                    ),
                    (
                        "isnan".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathIsNan)),
                    ),
                    (
                        "isinf".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathIsInf)),
                    ),
                    (
                        "isfinite".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::MathIsFinite)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "math".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "sys" => {
                let maxsize = rt.make_int(i64::MAX);
                let plat = rt.make_str(std::env::consts::OS);
                let argv_items: Vec<PyVal> = rt
                    .sys_argv
                    .clone()
                    .into_iter()
                    .map(|s| rt.make_str(s))
                    .collect();
                let argv = rt.make_list(argv_items);
                let path_items: Vec<PyVal> = rt
                    .sys_path
                    .clone()
                    .into_iter()
                    .map(|s| rt.make_str(s))
                    .collect();
                let path = rt.make_list(path_items);
                let ver = rt.make_str("3.14.0 (pyc)");
                let vinfo = {
                    let a = rt.make_int(3);
                    let b = rt.make_int(14);
                    let c = rt.make_int(0);
                    let d = rt.make_str("final");
                    let e = rt.make_int(0);
                    rt.alloc(PyObject::Tuple(vec![a, b, c, d, e]))
                };
                let byteorder = rt.make_str(if cfg!(target_endian = "little") {
                    "little"
                } else {
                    "big"
                });
                let prefix = rt.make_str(rt.prefix.clone());
                let base_prefix = rt.make_str(rt.base_prefix.clone());
                let exec_str = std::env::current_exe()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let executable = rt.make_str(exec_str);
                let flags_obj = {
                    let opt = rt.make_int(i64::from(rt.optimize));
                    let iso = rt.make_int(i64::from(rt.isolated));
                    let zero = rt.make_int(0);
                    let one = rt.make_int(1);
                    rt.alloc(PyObject::NativeObj {
                        type_name: "sys.flags".to_owned(),
                        attrs: vec![
                            ("debug".to_owned(), zero),
                            ("inspect".to_owned(), zero),
                            ("interactive".to_owned(), zero),
                            ("optimize".to_owned(), opt),
                            ("dont_write_bytecode".to_owned(), zero),
                            ("no_user_site".to_owned(), iso),
                            ("no_site".to_owned(), zero),
                            ("ignore_environment".to_owned(), iso),
                            ("verbose".to_owned(), zero),
                            ("bytes_warning".to_owned(), zero),
                            ("quiet".to_owned(), zero),
                            ("hash_randomization".to_owned(), one),
                            ("isolated".to_owned(), iso),
                            ("dev_mode".to_owned(), PyVal::FALSE),
                            ("utf8_mode".to_owned(), one),
                            ("safe_path".to_owned(), PyVal::from_bool(rt.isolated)),
                        ],
                        payload: NativePayload(Arc::new(())),
                    })
                };
                let exit_fn = rt.alloc(PyObject::NativeFn {
                    name: "exit".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        with_rt(|rt| {
                            let cls = rt
                                .exc_classes
                                .get("SystemExit")
                                .copied()
                                .unwrap_or(PyVal::NONE);
                            let exc = rt.alloc(PyObject::Exception(crate::heap::PyException::new(
                                cls,
                                "SystemExit".to_owned(),
                                args.to_vec(),
                                None,
                            )));
                            rt.inc_ref_val(exc);
                            crate::heap::set_thread_exc(Some(exc));
                            PyVal::NONE
                        })
                    })),
                });
                let stdout_write = rt.alloc(PyObject::NativeFn {
                    name: "write".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        let s = args.first().map(|v| fmt::py_str(*v)).unwrap_or_default();
                        let len = s.chars().count();
                        let unbuf = with_rt(|rt| rt.unbuffered);
                        let mut out = std::io::stdout().lock();
                        let _ = out.write_all(s.as_bytes());
                        if unbuf {
                            let _ = out.flush();
                        }
                        crate::heap::make_int(i64::try_from(len).unwrap_or(i64::MAX))
                    })),
                });
                let stdout_flush = rt.alloc(PyObject::NativeFn {
                    name: "flush".to_owned(),
                    func: NativeFnWrapper(Arc::new(|_, _| {
                        let _ = std::io::stdout().flush();
                        PyVal::NONE
                    })),
                });
                let utf8 = rt.make_str("utf-8");
                let stdout_obj = rt.alloc(PyObject::NativeObj {
                    type_name: "TextIOWrapper".to_owned(),
                    attrs: vec![
                        ("write".to_owned(), stdout_write),
                        ("flush".to_owned(), stdout_flush),
                        ("encoding".to_owned(), utf8),
                    ],
                    payload: NativePayload(Arc::new(())),
                });
                let stderr_write = rt.alloc(PyObject::NativeFn {
                    name: "write".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        let s = args.first().map(|v| fmt::py_str(*v)).unwrap_or_default();
                        let len = s.chars().count();
                        let unbuf = with_rt(|rt| rt.unbuffered);
                        let mut err = std::io::stderr().lock();
                        let _ = err.write_all(s.as_bytes());
                        if unbuf {
                            let _ = err.flush();
                        }
                        crate::heap::make_int(i64::try_from(len).unwrap_or(i64::MAX))
                    })),
                });
                let stderr_flush = rt.alloc(PyObject::NativeFn {
                    name: "flush".to_owned(),
                    func: NativeFnWrapper(Arc::new(|_, _| {
                        let _ = std::io::stderr().flush();
                        PyVal::NONE
                    })),
                });
                let stderr_obj = rt.alloc(PyObject::NativeObj {
                    type_name: "TextIOWrapper".to_owned(),
                    attrs: vec![
                        ("write".to_owned(), stderr_write),
                        ("flush".to_owned(), stderr_flush),
                        ("encoding".to_owned(), utf8),
                    ],
                    payload: NativePayload(Arc::new(())),
                });
                let mod_pairs: Vec<(PyVal, PyVal)> = rt
                    .modules
                    .clone()
                    .into_iter()
                    .map(|(k, v)| (rt.make_str(k), v))
                    .collect();
                let modules_dict = rt.make_dict_fast(mod_pairs);
                let meta_path = rt.make_list(Vec::new());
                let path_hooks = rt.make_list(Vec::new());
                let path_importer_cache = rt.make_dict_fast(Vec::new());
                let mut attrs = vec![
                    ("maxsize".to_owned(), maxsize),
                    ("platform".to_owned(), plat),
                    ("argv".to_owned(), argv),
                    ("path".to_owned(), path),
                    ("meta_path".to_owned(), meta_path),
                    ("path_hooks".to_owned(), path_hooks),
                    ("path_importer_cache".to_owned(), path_importer_cache),
                    ("version".to_owned(), ver),
                    ("version_info".to_owned(), vinfo),
                    ("byteorder".to_owned(), byteorder),
                    ("prefix".to_owned(), prefix),
                    ("base_prefix".to_owned(), base_prefix),
                    ("executable".to_owned(), executable),
                    ("flags".to_owned(), flags_obj),
                    ("exit".to_owned(), exit_fn),
                    ("stdout".to_owned(), stdout_obj),
                    ("stderr".to_owned(), stderr_obj),
                    ("modules".to_owned(), modules_dict),
                    (
                        "intern".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::SysIntern)),
                    ),
                    (
                        "_getframe".to_owned(),
                        crate::frame::build_sys_getframe_fn(),
                    ),
                    ("exc_info".to_owned(), crate::frame::build_sys_exc_info_fn()),
                    (
                        "exception".to_owned(),
                        crate::frame::build_sys_exception_fn(),
                    ),
                    ("settrace".to_owned(), crate::frame::build_sys_settrace_fn()),
                    ("gettrace".to_owned(), crate::frame::build_sys_gettrace_fn()),
                    (
                        "setprofile".to_owned(),
                        crate::frame::build_sys_setprofile_fn(),
                    ),
                    (
                        "getprofile".to_owned(),
                        crate::frame::build_sys_getprofile_fn(),
                    ),
                ];
                let mon_mod = crate::frame::build_sys_monitoring_module();
                rt.modules.insert("sys.monitoring".to_owned(), mon_mod);
                attrs.push(("monitoring".to_owned(), mon_mod));
                if rt.frozen {
                    attrs.push(("frozen".to_owned(), PyVal::TRUE));
                }
                rt.alloc(PyObject::Module {
                    name: "sys".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "sys.monitoring" => crate::frame::build_sys_monitoring_module(),
            "time" => {
                let attrs = vec![
                    (
                        "perf_counter".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::TimePerfCounter)),
                    ),
                    (
                        "time".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::TimeTime)),
                    ),
                    (
                        "sleep".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::TimeSleep)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "time".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "functools" => {
                let attrs = vec![(
                    "reduce".to_owned(),
                    rt.alloc(PyObject::BuiltinFn(BuiltinId::FunctoolsReduce)),
                )];
                rt.alloc(PyObject::Module {
                    name: "functools".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "gc" => {
                let attrs = vec![
                    (
                        "collect".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcCollect)),
                    ),
                    (
                        "enable".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcEnable)),
                    ),
                    (
                        "disable".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcDisable)),
                    ),
                    (
                        "isenabled".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcIsEnabled)),
                    ),
                    (
                        "get_count".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcGetCount)),
                    ),
                    (
                        "get_stats".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::GcGetStats)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "gc".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "weakref" => {
                let attrs = vec![(
                    "ref".to_owned(),
                    rt.alloc(PyObject::BuiltinFn(BuiltinId::WeakRefNew)),
                )];
                rt.alloc(PyObject::Module {
                    name: "weakref".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "threading" => {
                let attrs = vec![
                    (
                        "Thread".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingThread)),
                    ),
                    (
                        "Lock".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingLock)),
                    ),
                    (
                        "RLock".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingRLock)),
                    ),
                    (
                        "Event".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingEvent)),
                    ),
                    (
                        "get_ident".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingCurrentIdent)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "threading".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "_thread" => {
                let attrs = vec![
                    (
                        "allocate_lock".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingLock)),
                    ),
                    (
                        "RLock".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingRLock)),
                    ),
                    (
                        "get_ident".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ThreadingCurrentIdent)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "_thread".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "queue" => {
                let attrs = vec![(
                    "Queue".to_owned(),
                    rt.alloc(PyObject::BuiltinFn(BuiltinId::QueueNew)),
                )];
                rt.alloc(PyObject::Module {
                    name: "queue".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "asyncio" => {
                let attrs = vec![
                    (
                        "run".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::AsyncioRun)),
                    ),
                    (
                        "sleep".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::AsyncioSleep)),
                    ),
                    (
                        "gather".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::AsyncioGather)),
                    ),
                    (
                        "create_task".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::AsyncioCreateTask)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "asyncio".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "contextvars" => {
                let attrs = vec![
                    (
                        "ContextVar".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ContextVarNew)),
                    ),
                    (
                        "Context".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::ContextNew)),
                    ),
                    (
                        "copy_context".to_owned(),
                        rt.alloc(PyObject::BuiltinFn(BuiltinId::CopyContext)),
                    ),
                ];
                rt.alloc(PyObject::Module {
                    name: "contextvars".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "builtins" => {
                let attrs: Vec<(String, PyVal)> =
                    rt.builtins.iter().map(|(k, &v)| (k.clone(), v)).collect();
                rt.alloc(PyObject::Module {
                    name: "builtins".to_owned(),
                    attrs: OrderedAttrMap::from_vec(attrs),
                })
            }
            "pyc_bundle" => {
                let list_assets = rt.alloc(PyObject::NativeFn {
                    name: "list_assets".to_owned(),
                    func: NativeFnWrapper(Arc::new(|_, _| {
                        with_rt(|rt| {
                            let mut names: Vec<String> =
                                rt.bundled_assets.keys().cloned().collect();
                            names.sort();
                            let vals: Vec<PyVal> =
                                names.into_iter().map(|n| rt.make_str(n)).collect();
                            rt.make_list(vals)
                        })
                    })),
                });
                let has_asset = rt.alloc(PyObject::NativeFn {
                    name: "has_asset".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        let key = args.first().map(|v| fmt::py_str(*v)).unwrap_or_default();
                        let found = with_rt(|rt| rt.bundled_assets.contains_key(&key));
                        PyVal::from_bool(found)
                    })),
                });
                let read_bytes = rt.alloc(PyObject::NativeFn {
                    name: "read_bytes".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        let Some(&a0) = args.first() else {
                            return crate::heap::raise_msg(
                                "TypeError",
                                "read_bytes() requires asset name",
                            );
                        };
                        let key = fmt::py_str(a0);
                        with_rt_mut(|rt| match rt.bundled_assets.get(&key).cloned() {
                            Some(data) => rt.alloc(PyObject::Bytes(data)),
                            None => rt.raise_msg(
                                "FileNotFoundError",
                                format!("bundled asset not found: {key}"),
                            ),
                        })
                    })),
                });
                let read_text = rt.alloc(PyObject::NativeFn {
                    name: "read_text".to_owned(),
                    func: NativeFnWrapper(Arc::new(|args, _| {
                        let Some(&a0) = args.first() else {
                            return with_rt_mut(|rt| {
                                rt.raise_msg("TypeError", "read_text() requires asset name")
                            });
                        };
                        let key = fmt::py_str(a0);
                        with_rt_mut(|rt| match rt.bundled_assets.get(&key).cloned() {
                            Some(data) => match String::from_utf8(data) {
                                Ok(s) => rt.make_str(s),
                                Err(e) => rt.raise_msg(
                                    "UnicodeDecodeError",
                                    format!("asset '{key}' is not valid UTF-8: {e}"),
                                ),
                            },
                            None => rt.raise_msg(
                                "FileNotFoundError",
                                format!("bundled asset not found: {key}"),
                            ),
                        })
                    })),
                });
                rt.alloc(PyObject::Module {
                    name: "pyc_bundle".to_owned(),
                    attrs: OrderedAttrMap::from_vec(vec![
                        ("list_assets".to_owned(), list_assets),
                        ("has_asset".to_owned(), has_asset),
                        ("read_bytes".to_owned(), read_bytes),
                        ("read_text".to_owned(), read_text),
                    ]),
                })
            }
            _ => return None,
        };
        rt.inc_ref_val(m);
        rt.modules.insert(name.to_owned(), m);
        Some(m)
    })
}
