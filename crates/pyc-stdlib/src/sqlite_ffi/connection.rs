//! `sqlite3.Connection` wrapper and transaction management.

#[allow(unused_imports)]
use super::*;

pub(super) fn make_conn_obj(db: raw::DbHandle, isolation_level: Option<String>) -> PyVal {
    let payload = Arc::new(ConnPayload {
        inner: Mutex::new(ConnInner {
            db,
            isolation_level,
            row_factory: PyVal::NONE,
            udf_refs: Vec::new(),
        }),
    });
    let self_holder: Arc<Mutex<PyVal>> = Arc::new(Mutex::new(PyVal::NONE));

    let p_cur = Arc::clone(&payload);
    let sh_cur = Arc::clone(&self_holder);
    let p_exec = Arc::clone(&payload);
    let sh_exec = Arc::clone(&self_holder);
    let p_many = Arc::clone(&payload);
    let sh_many = Arc::clone(&self_holder);
    let p_script = Arc::clone(&payload);
    let sh_script = Arc::clone(&self_holder);
    let p_commit = Arc::clone(&payload);
    let p_rollback = Arc::clone(&payload);
    let p_close = Arc::clone(&payload);
    let sh_enter = Arc::clone(&self_holder);
    let p_exit = Arc::clone(&payload);
    let p_fn = Arc::clone(&payload);
    let p_agg = Arc::clone(&payload);
    let p_bak = Arc::clone(&payload);
    let p_ga = Arc::clone(&payload);
    let p_sa = Arc::clone(&payload);

    let attrs = vec![
        (
            "cursor".to_owned(),
            make_fn("Connection.cursor", move |_, _| {
                if let Ok(inner) = p_cur.inner.lock()
                    && !inner.db.is_open()
                {
                    return raise_exc("ProgrammingError", "Cannot operate on a closed database.");
                }
                let conn_val = sh_cur.lock().map(|g| *g).unwrap_or(PyVal::NONE);
                make_cursor_obj(Arc::clone(&p_cur), conn_val)
            }),
        ),
        (
            "execute".to_owned(),
            make_fn("Connection.execute", move |args, kwargs| {
                let conn_val = sh_exec.lock().map(|g| *g).unwrap_or(PyVal::NONE);
                let cur = make_cursor_obj(Arc::clone(&p_exec), conn_val);
                let m = ops::py_getattr(cur, "execute");
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                ops::call_value(m, args, kwargs)
            }),
        ),
        (
            "executemany".to_owned(),
            make_fn("Connection.executemany", move |args, kwargs| {
                let conn_val = sh_many.lock().map(|g| *g).unwrap_or(PyVal::NONE);
                let cur = make_cursor_obj(Arc::clone(&p_many), conn_val);
                let m = ops::py_getattr(cur, "executemany");
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                ops::call_value(m, args, kwargs)
            }),
        ),
        (
            "executescript".to_owned(),
            make_fn("Connection.executescript", move |args, kwargs| {
                let conn_val = sh_script.lock().map(|g| *g).unwrap_or(PyVal::NONE);
                let cur = make_cursor_obj(Arc::clone(&p_script), conn_val);
                let m = ops::py_getattr(cur, "executescript");
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                ops::call_value(m, args, kwargs)
            }),
        ),
        (
            "commit".to_owned(),
            make_fn("Connection.commit", move |_, _| {
                let Ok(inner) = p_commit.inner.lock() else {
                    return PyVal::NONE;
                };
                if !inner.db.is_open() {
                    return raise_exc("ProgrammingError", "Cannot operate on a closed database.");
                }
                if inner.db.in_transaction()
                    && let Err(e) = inner.db.exec_simple("COMMIT")
                {
                    return raise_sql_error(e);
                }
                PyVal::NONE
            }),
        ),
        (
            "rollback".to_owned(),
            make_fn("Connection.rollback", move |_, _| {
                let Ok(inner) = p_rollback.inner.lock() else {
                    return PyVal::NONE;
                };
                if !inner.db.is_open() {
                    return raise_exc("ProgrammingError", "Cannot operate on a closed database.");
                }
                if inner.db.in_transaction()
                    && let Err(e) = inner.db.exec_simple("ROLLBACK")
                {
                    return raise_sql_error(e);
                }
                PyVal::NONE
            }),
        ),
        (
            "close".to_owned(),
            make_fn("Connection.close", move |_, _| {
                if let Ok(mut inner) = p_close.inner.lock() {
                    inner.db.close();
                }
                PyVal::NONE
            }),
        ),
        (
            "__enter__".to_owned(),
            make_fn("Connection.__enter__", move |_, _| {
                sh_enter.lock().map(|g| *g).unwrap_or(PyVal::NONE)
            }),
        ),
        (
            "__exit__".to_owned(),
            make_fn("Connection.__exit__", move |args, _| {
                let exc_type = args.first().copied().unwrap_or(PyVal::NONE);
                let Ok(inner) = p_exit.inner.lock() else {
                    return PyVal::FALSE;
                };
                if inner.db.is_open() && inner.db.in_transaction() {
                    let stmt = if exc_type.is_none() {
                        "COMMIT"
                    } else {
                        "ROLLBACK"
                    };
                    if let Err(e) = inner.db.exec_simple(stmt) {
                        return raise_sql_error(e);
                    }
                }
                PyVal::FALSE
            }),
        ),
        (
            "create_function".to_owned(),
            make_fn("Connection.create_function", move |args, kwargs| {
                let Some(name) = args
                    .first()
                    .copied()
                    .or_else(|| kw_get(kwargs, "name"))
                    .and_then(as_str_exact)
                else {
                    return raise_exc("TypeError", "create_function() missing 'name'");
                };
                let narg = args
                    .get(1)
                    .copied()
                    .or_else(|| kw_get(kwargs, "narg"))
                    .and_then(as_int_exact)
                    .unwrap_or(-1) as i32;
                let func = args
                    .get(2)
                    .copied()
                    .or_else(|| kw_get(kwargs, "func"))
                    .unwrap_or(PyVal::NONE);
                let deterministic = kw_get(kwargs, "deterministic")
                    .map(ops::py_truthy)
                    .unwrap_or(false);

                let Ok(mut inner) = p_fn.inner.lock() else {
                    return raise_exc("OperationalError", "connection lock poisoned");
                };
                if func.is_none() {
                    if let Err(e) = inner.db.register_scalar(&name, narg, deterministic, None) {
                        return raise_sql_error(e);
                    }
                    return PyVal::NONE;
                }
                inc_ref(func);
                inner.udf_refs.push(func);
                let cb = Box::new(move |sql_args: &[SqlVal]| -> Result<SqlVal, String> {
                    let py_args: Vec<PyVal> = sql_args.iter().map(sql_to_py).collect();
                    let ret = ops::call_value(func, &py_args, &[]);
                    if ops::has_exc() {
                        let exc = ops::get_exc();
                        let msg = fmt::py_str(exc);
                        ops::clear_exc();
                        return Err(format!("user-defined function raised exception: {msg}"));
                    }
                    py_to_sql(ret)
                });
                if let Err(e) = inner
                    .db
                    .register_scalar(&name, narg, deterministic, Some(cb))
                {
                    return raise_sql_error(e);
                }
                PyVal::NONE
            }),
        ),
        (
            "create_aggregate".to_owned(),
            make_fn("Connection.create_aggregate", move |args, kwargs| {
                let Some(name) = args
                    .first()
                    .copied()
                    .or_else(|| kw_get(kwargs, "name"))
                    .and_then(as_str_exact)
                else {
                    return raise_exc("TypeError", "create_aggregate() missing 'name'");
                };
                let narg = args
                    .get(1)
                    .copied()
                    .or_else(|| kw_get(kwargs, "n_arg"))
                    .or_else(|| kw_get(kwargs, "num_params"))
                    .and_then(as_int_exact)
                    .unwrap_or(-1) as i32;
                let cls = args
                    .get(2)
                    .copied()
                    .or_else(|| kw_get(kwargs, "aggregate_class"))
                    .unwrap_or(PyVal::NONE);

                let Ok(mut inner) = p_agg.inner.lock() else {
                    return raise_exc("OperationalError", "connection lock poisoned");
                };
                if cls.is_none() {
                    if let Err(e) = inner.db.register_scalar(&name, narg, false, None) {
                        return raise_sql_error(e);
                    }
                    return PyVal::NONE;
                }
                inc_ref(cls);
                inner.udf_refs.push(cls);

                let step_cb = Box::new(
                    move |slot: &mut Option<u64>, sql_args: &[SqlVal]| -> Result<(), String> {
                        let inst = match *slot {
                            Some(bits) => PyVal::from_bits(bits),
                            None => {
                                let obj = ops::call_value(cls, &[], &[]);
                                if ops::has_exc() {
                                    let msg = fmt::py_str(ops::get_exc());
                                    ops::clear_exc();
                                    return Err(format!(
                                        "user-defined aggregate '__init__' raised: {msg}"
                                    ));
                                }
                                inc_ref(obj);
                                *slot = Some(obj.to_bits());
                                obj
                            }
                        };
                        let step_m = ops::py_getattr(inst, "step");
                        if ops::has_exc() {
                            let msg = fmt::py_str(ops::get_exc());
                            ops::clear_exc();
                            return Err(msg);
                        }
                        let py_args: Vec<PyVal> = sql_args.iter().map(sql_to_py).collect();
                        let _ = ops::call_value(step_m, &py_args, &[]);
                        if ops::has_exc() {
                            let msg = fmt::py_str(ops::get_exc());
                            ops::clear_exc();
                            return Err(format!("user-defined aggregate 'step' raised: {msg}"));
                        }
                        Ok(())
                    },
                );

                let final_cb = Box::new(move |slot: Option<u64>| -> Result<SqlVal, String> {
                    let Some(bits) = slot else {
                        return Ok(SqlVal::Null);
                    };
                    let inst = PyVal::from_bits(bits);
                    let fin_m = ops::py_getattr(inst, "finalize");
                    if ops::has_exc() {
                        let msg = fmt::py_str(ops::get_exc());
                        ops::clear_exc();
                        dec_ref(inst);
                        return Err(msg);
                    }
                    let ret = ops::call_value(fin_m, &[], &[]);
                    dec_ref(inst);
                    if ops::has_exc() {
                        let msg = fmt::py_str(ops::get_exc());
                        ops::clear_exc();
                        return Err(format!("user-defined aggregate 'finalize' raised: {msg}"));
                    }
                    py_to_sql(ret)
                });

                if let Err(e) = inner.db.register_aggregate(&name, narg, step_cb, final_cb) {
                    return raise_sql_error(e);
                }
                PyVal::NONE
            }),
        ),
        (
            "backup".to_owned(),
            make_fn("Connection.backup", move |args, kwargs| {
                let target_val = args
                    .first()
                    .copied()
                    .or_else(|| kw_get(kwargs, "target"))
                    .unwrap_or(PyVal::NONE);
                let Some(target_arc) = extract_payload::<Arc<ConnPayload>>(target_val) else {
                    return raise_exc(
                        "TypeError",
                        "backup() argument 'target' must be sqlite3.Connection",
                    );
                };
                if Arc::ptr_eq(&p_bak, &target_arc) {
                    return raise_exc("ValueError", "Cannot back up database to itself");
                }
                let pages = kw_get(kwargs, "pages")
                    .or_else(|| args.get(1).copied())
                    .and_then(as_int_exact)
                    .unwrap_or(-1) as i32;
                let progress_fn = kw_get(kwargs, "progress")
                    .or_else(|| args.get(2).copied())
                    .filter(|v| !v.is_none());
                let name = kw_get(kwargs, "name")
                    .or_else(|| args.get(3).copied())
                    .and_then(as_str_exact)
                    .unwrap_or_else(|| "main".to_owned());
                let sleep_secs = kw_get(kwargs, "sleep")
                    .or_else(|| args.get(4).copied())
                    .and_then(|v| v.as_float().or_else(|| as_int_exact(v).map(|n| n as f64)))
                    .unwrap_or(0.25);

                // Acquire both locks in deterministic pointer address order to avoid deadlock.
                let src_addr = Arc::as_ptr(&p_bak) as usize;
                let dst_addr = Arc::as_ptr(&target_arc) as usize;
                let (src_guard, dst_guard) = if src_addr < dst_addr {
                    let Ok(s) = p_bak.inner.lock() else {
                        return raise_exc("OperationalError", "source lock poisoned");
                    };
                    let Ok(d) = target_arc.inner.lock() else {
                        return raise_exc("OperationalError", "target lock poisoned");
                    };
                    (s, d)
                } else {
                    let Ok(d) = target_arc.inner.lock() else {
                        return raise_exc("OperationalError", "target lock poisoned");
                    };
                    let Ok(s) = p_bak.inner.lock() else {
                        return raise_exc("OperationalError", "source lock poisoned");
                    };
                    (s, d)
                };

                let res = if let Some(pfn) = progress_fn {
                    src_guard.db.backup_to(
                        &dst_guard.db,
                        &name,
                        pages,
                        sleep_secs,
                        Some(move |status: i32, rem: i32, tot: i32| {
                            let _ = ops::call_value(
                                pfn,
                                &[
                                    py_int_val(i64::from(status)),
                                    py_int_val(i64::from(rem)),
                                    py_int_val(i64::from(tot)),
                                ],
                                &[],
                            );
                            if ops::has_exc() {
                                let msg = fmt::py_str(ops::get_exc());
                                ops::clear_exc();
                                return Err(msg);
                            }
                            Ok(())
                        }),
                    )
                } else {
                    src_guard
                        .db
                        .backup_to::<fn(i32, i32, i32) -> Result<(), String>>(
                            &dst_guard.db,
                            &name,
                            pages,
                            sleep_secs,
                            None,
                        )
                };
                match res {
                    Ok(()) => PyVal::NONE,
                    Err(e) => raise_sql_error(e),
                }
            }),
        ),
        (
            "__getattr__".to_owned(),
            make_fn("Connection.__getattr__", move |args, _| {
                let name = args
                    .first()
                    .and_then(|&v| as_str_exact(v))
                    .unwrap_or_default();
                let Ok(inner) = p_ga.inner.lock() else {
                    return raise_exc("AttributeError", name);
                };
                match name.as_str() {
                    "in_transaction" => PyVal::from_bool(inner.db.in_transaction()),
                    "total_changes" => py_int_val(inner.db.total_changes()),
                    "row_factory" => inner.row_factory,
                    "isolation_level" => match &inner.isolation_level {
                        Some(s) => py_str_val(s.clone()),
                        None => PyVal::NONE,
                    },
                    _ => raise_exc(
                        "AttributeError",
                        format!("'sqlite3.Connection' object has no attribute '{name}'"),
                    ),
                }
            }),
        ),
        (
            "__setattr__".to_owned(),
            make_fn("Connection.__setattr__", move |args, _| {
                let name = args
                    .first()
                    .and_then(|&v| as_str_exact(v))
                    .unwrap_or_default();
                let val = args.get(1).copied().unwrap_or(PyVal::NONE);
                let Ok(mut inner) = p_sa.inner.lock() else {
                    return PyVal::NONE;
                };
                match name.as_str() {
                    "row_factory" => {
                        if !inner.row_factory.is_none() {
                            dec_ref(inner.row_factory);
                        }
                        if !val.is_none() {
                            inc_ref(val);
                        }
                        inner.row_factory = val;
                        PyVal::NONE
                    }
                    "isolation_level" => {
                        if val.is_none() {
                            inner.isolation_level = None;
                            PyVal::NONE
                        } else if let Some(s) = as_str_exact(val) {
                            let up = s.to_ascii_uppercase();
                            if matches!(up.as_str(), "" | "DEFERRED" | "IMMEDIATE" | "EXCLUSIVE") {
                                inner.isolation_level = Some(up);
                                PyVal::NONE
                            } else {
                                raise_exc("ValueError", format!("invalid isolation_level: {s}"))
                            }
                        } else {
                            raise_exc("TypeError", "isolation_level must be str or None")
                        }
                    }
                    _ => raise_exc(
                        "AttributeError",
                        format!("'sqlite3.Connection' object has no attribute '{name}'"),
                    ),
                }
            }),
        ),
    ];

    let obj = make_native_obj_with("sqlite3.Connection", attrs, payload);
    if let Ok(mut g) = self_holder.lock() {
        *g = obj;
    }
    obj
}
