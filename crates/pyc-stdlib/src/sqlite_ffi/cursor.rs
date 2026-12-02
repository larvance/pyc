//! `sqlite3.Cursor` wrapper and query execution.

#[allow(unused_imports)]
use super::*;

pub(super) fn make_cursor_obj(conn: Arc<ConnPayload>, conn_val: PyVal) -> PyVal {
    inc_ref(conn_val);
    let payload = Arc::new(CursorPayload {
        conn,
        conn_val,
        state: Mutex::new(CursorState {
            columns: Vec::new(),
            rows: Vec::new(),
            pos: 0,
            rowcount: -1,
            lastrowid: 0,
            arraysize: 1,
            row_factory: None,
            closed: false,
            has_description: false,
        }),
    });

    // Self-holder to pass cursor object itself into row_factory(cursor, row) and return self from execute().
    let self_holder: Arc<Mutex<PyVal>> = Arc::new(Mutex::new(PyVal::NONE));

    let p_exec = Arc::clone(&payload);
    let sh_exec = Arc::clone(&self_holder);
    let p_many = Arc::clone(&payload);
    let sh_many = Arc::clone(&self_holder);
    let p_script = Arc::clone(&payload);
    let sh_script = Arc::clone(&self_holder);
    let p_one = Arc::clone(&payload);
    let sh_one = Arc::clone(&self_holder);
    let p_fetchmany = Arc::clone(&payload);
    let sh_fetchmany = Arc::clone(&self_holder);
    let p_all = Arc::clone(&payload);
    let sh_all = Arc::clone(&self_holder);
    let p_close = Arc::clone(&payload);
    let p_iter = Arc::clone(&self_holder);
    let p_next = Arc::clone(&payload);
    let sh_next = Arc::clone(&self_holder);
    let p_ga = Arc::clone(&payload);
    let p_sa = Arc::clone(&payload);

    let attrs = vec![
        (
            "execute".to_owned(),
            make_fn("Cursor.execute", move |args, _| {
                let Some(sql) = args.first().and_then(|&v| as_str_exact(v)) else {
                    return raise_exc("TypeError", "execute() argument 1 must be str");
                };
                if let Ok(st) = p_exec.state.lock()
                    && st.closed
                {
                    return raise_exc("ProgrammingError", "Cannot operate on a closed cursor.");
                }
                let params = match args.get(1).copied() {
                    None => raw::BindParams::None,
                    Some(v) if v.is_none() => raw::BindParams::None,
                    Some(v) => match extract_bind_params(v) {
                        Ok(bp) => bp,
                        Err(e) => return raise_exc("ProgrammingError", e),
                    },
                };
                let res = {
                    let Ok(inner) = p_exec.conn.inner.lock() else {
                        return raise_exc("OperationalError", "connection lock poisoned");
                    };
                    if !inner.db.is_open() {
                        return raise_exc(
                            "ProgrammingError",
                            "Cannot operate on a closed database.",
                        );
                    }
                    if let Err(e) = begin_if_needed(&inner, &sql) {
                        return raise_sql_error(e);
                    }
                    inner.db.execute_one(&sql, &params)
                };
                match res {
                    Ok(qr) => {
                        if let Ok(mut st) = p_exec.state.lock() {
                            st.has_description = qr.is_select;
                            st.columns = qr.columns;
                            st.rows = qr.rows;
                            st.pos = 0;
                            st.rowcount = qr.changes;
                            st.lastrowid = qr.last_rowid;
                        }
                        sh_exec.lock().map(|g| *g).unwrap_or(PyVal::NONE)
                    }
                    Err(e) => raise_sql_error(e),
                }
            }),
        ),
        (
            "executemany".to_owned(),
            make_fn("Cursor.executemany", move |args, _| {
                let Some(sql) = args.first().and_then(|&v| as_str_exact(v)) else {
                    return raise_exc("TypeError", "executemany() argument 1 must be str");
                };
                let Some(&seq_val) = args.get(1) else {
                    return raise_exc("TypeError", "executemany() requires 2 arguments");
                };
                if let Ok(st) = p_many.state.lock()
                    && st.closed
                {
                    return raise_exc("ProgrammingError", "Cannot operate on a closed cursor.");
                }
                let it = ops::py_get_iter(seq_val);
                if ops::has_exc() {
                    return PyVal::NONE;
                }
                let mut total_changes: i64 = 0;
                let mut last_rowid: i64 = 0;
                loop {
                    let item = ops::py_iter_next(it);
                    if ops::has_exc() {
                        if is_stop_iteration_exc() {
                            ops::clear_exc();
                            break;
                        }
                        return PyVal::NONE;
                    }
                    if item == PyVal::STOP_ITER {
                        break;
                    }
                    let bp = match extract_bind_params(item) {
                        Ok(bp) => bp,
                        Err(e) => return raise_exc("ProgrammingError", e),
                    };
                    let res = {
                        let Ok(inner) = p_many.conn.inner.lock() else {
                            return raise_exc("OperationalError", "connection lock poisoned");
                        };
                        if !inner.db.is_open() {
                            return raise_exc(
                                "ProgrammingError",
                                "Cannot operate on a closed database.",
                            );
                        }
                        if let Err(e) = begin_if_needed(&inner, &sql) {
                            return raise_sql_error(e);
                        }
                        inner.db.execute_one(&sql, &bp)
                    };
                    match res {
                        Ok(qr) => {
                            if qr.changes >= 0 {
                                total_changes += qr.changes;
                            }
                            last_rowid = qr.last_rowid;
                        }
                        Err(e) => return raise_sql_error(e),
                    }
                }
                if let Ok(mut st) = p_many.state.lock() {
                    st.has_description = false;
                    st.columns.clear();
                    st.rows.clear();
                    st.pos = 0;
                    st.rowcount = total_changes;
                    st.lastrowid = last_rowid;
                }
                sh_many.lock().map(|g| *g).unwrap_or(PyVal::NONE)
            }),
        ),
        (
            "executescript".to_owned(),
            make_fn("Cursor.executescript", move |args, _| {
                let Some(sql) = args.first().and_then(|&v| as_str_exact(v)) else {
                    return raise_exc("TypeError", "executescript() argument 1 must be str");
                };
                if let Ok(st) = p_script.state.lock()
                    && st.closed
                {
                    return raise_exc("ProgrammingError", "Cannot operate on a closed cursor.");
                }
                let res = {
                    let Ok(inner) = p_script.conn.inner.lock() else {
                        return raise_exc("OperationalError", "connection lock poisoned");
                    };
                    if !inner.db.is_open() {
                        return raise_exc(
                            "ProgrammingError",
                            "Cannot operate on a closed database.",
                        );
                    }
                    if inner.db.in_transaction() {
                        let _ = inner.db.exec_simple("COMMIT");
                    }
                    inner.db.exec_simple(&sql)
                };
                match res {
                    Ok(()) => {
                        if let Ok(mut st) = p_script.state.lock() {
                            st.has_description = false;
                            st.columns.clear();
                            st.rows.clear();
                            st.pos = 0;
                            st.rowcount = -1;
                        }
                        sh_script.lock().map(|g| *g).unwrap_or(PyVal::NONE)
                    }
                    Err(e) => raise_sql_error(e),
                }
            }),
        ),
        (
            "fetchone".to_owned(),
            make_fn("Cursor.fetchone", move |_, _| {
                let row_opt = {
                    let Ok(mut st) = p_one.state.lock() else {
                        return PyVal::NONE;
                    };
                    if st.closed {
                        return raise_exc("ProgrammingError", "Cannot operate on a closed cursor.");
                    }
                    if st.pos < st.rows.len() {
                        let r = st.rows[st.pos].clone();
                        st.pos += 1;
                        Some(r)
                    } else {
                        None
                    }
                };
                match row_opt {
                    Some(r) => {
                        let cur_obj = sh_one.lock().map(|g| *g).unwrap_or(PyVal::NONE);
                        format_row_for_cursor(cur_obj, &p_one, &r)
                    }
                    None => PyVal::NONE,
                }
            }),
        ),
        (
            "fetchmany".to_owned(),
            make_fn("Cursor.fetchmany", move |args, kwargs| {
                let size_arg = args.first().copied().or_else(|| kw_get(kwargs, "size"));
                let batch = {
                    let Ok(mut st) = p_fetchmany.state.lock() else {
                        return py_list_val(Vec::new());
                    };
                    if st.closed {
                        return raise_exc("ProgrammingError", "Cannot operate on a closed cursor.");
                    }
                    let sz = match size_arg {
                        Some(v) if !v.is_none() => as_int_exact(v).unwrap_or(1).max(0) as usize,
                        _ => st.arraysize,
                    };
                    let end = (st.pos + sz).min(st.rows.len());
                    let slice = st.rows[st.pos..end].to_vec();
                    st.pos = end;
                    slice
                };
                let cur_obj = sh_fetchmany.lock().map(|g| *g).unwrap_or(PyVal::NONE);
                let mut out = Vec::with_capacity(batch.len());
                for r in &batch {
                    let v = format_row_for_cursor(cur_obj, &p_fetchmany, r);
                    if ops::has_exc() {
                        return PyVal::NONE;
                    }
                    out.push(v);
                }
                py_list_val(out)
            }),
        ),
        (
            "fetchall".to_owned(),
            make_fn("Cursor.fetchall", move |_, _| {
                let batch = {
                    let Ok(mut st) = p_all.state.lock() else {
                        return py_list_val(Vec::new());
                    };
                    if st.closed {
                        return raise_exc("ProgrammingError", "Cannot operate on a closed cursor.");
                    }
                    let slice = st.rows[st.pos..].to_vec();
                    st.pos = st.rows.len();
                    slice
                };
                let cur_obj = sh_all.lock().map(|g| *g).unwrap_or(PyVal::NONE);
                let mut out = Vec::with_capacity(batch.len());
                for r in &batch {
                    let v = format_row_for_cursor(cur_obj, &p_all, r);
                    if ops::has_exc() {
                        return PyVal::NONE;
                    }
                    out.push(v);
                }
                py_list_val(out)
            }),
        ),
        (
            "close".to_owned(),
            make_fn("Cursor.close", move |_, _| {
                if let Ok(mut st) = p_close.state.lock() {
                    st.closed = true;
                    st.rows.clear();
                }
                PyVal::NONE
            }),
        ),
        (
            "__iter__".to_owned(),
            make_fn("Cursor.__iter__", move |_, _| {
                p_iter.lock().map(|g| *g).unwrap_or(PyVal::NONE)
            }),
        ),
        (
            "__next__".to_owned(),
            make_fn("Cursor.__next__", move |_, _| {
                let row_opt = {
                    let Ok(mut st) = p_next.state.lock() else {
                        return raise_exc("StopIteration", "");
                    };
                    if st.closed {
                        return raise_exc("ProgrammingError", "Cannot operate on a closed cursor.");
                    }
                    if st.pos < st.rows.len() {
                        let r = st.rows[st.pos].clone();
                        st.pos += 1;
                        Some(r)
                    } else {
                        None
                    }
                };
                match row_opt {
                    Some(r) => {
                        let cur_obj = sh_next.lock().map(|g| *g).unwrap_or(PyVal::NONE);
                        format_row_for_cursor(cur_obj, &p_next, &r)
                    }
                    None => raise_exc("StopIteration", ""),
                }
            }),
        ),
        (
            "__getattr__".to_owned(),
            make_fn("Cursor.__getattr__", move |args, _| {
                let name = args
                    .first()
                    .and_then(|&v| as_str_exact(v))
                    .unwrap_or_default();
                let Ok(st) = p_ga.state.lock() else {
                    return raise_exc("AttributeError", name);
                };
                match name.as_str() {
                    "description" => {
                        if !st.has_description {
                            PyVal::NONE
                        } else {
                            let tuples: Vec<PyVal> = st
                                .columns
                                .iter()
                                .map(|c| {
                                    py_tuple_val(vec![
                                        py_str_val(c.clone()),
                                        PyVal::NONE,
                                        PyVal::NONE,
                                        PyVal::NONE,
                                        PyVal::NONE,
                                        PyVal::NONE,
                                        PyVal::NONE,
                                    ])
                                })
                                .collect();
                            py_tuple_val(tuples)
                        }
                    }
                    "rowcount" => py_int_val(st.rowcount),
                    "lastrowid" => py_int_val(st.lastrowid),
                    "arraysize" => py_int_val(st.arraysize as i64),
                    "connection" => p_ga.conn_val,
                    "row_factory" => match st.row_factory {
                        Some(v) => v,
                        None => p_ga
                            .conn
                            .inner
                            .lock()
                            .map(|c| c.row_factory)
                            .unwrap_or(PyVal::NONE),
                    },
                    _ => raise_exc(
                        "AttributeError",
                        format!("'sqlite3.Cursor' object has no attribute '{name}'"),
                    ),
                }
            }),
        ),
        (
            "__setattr__".to_owned(),
            make_fn("Cursor.__setattr__", move |args, _| {
                let name = args
                    .first()
                    .and_then(|&v| as_str_exact(v))
                    .unwrap_or_default();
                let val = args.get(1).copied().unwrap_or(PyVal::NONE);
                let Ok(mut st) = p_sa.state.lock() else {
                    return PyVal::NONE;
                };
                match name.as_str() {
                    "row_factory" => {
                        if let Some(old) = st.row_factory.take()
                            && !old.is_none()
                        {
                            dec_ref(old);
                        }
                        if !val.is_none() {
                            inc_ref(val);
                        }
                        st.row_factory = Some(val);
                        PyVal::NONE
                    }
                    "arraysize" => {
                        st.arraysize = as_int_exact(val).unwrap_or(1).max(1) as usize;
                        PyVal::NONE
                    }
                    _ => raise_exc(
                        "AttributeError",
                        format!("'sqlite3.Cursor' object has no attribute '{name}'"),
                    ),
                }
            }),
        ),
    ];

    let obj = make_native_obj_with("sqlite3.Cursor", attrs, payload);
    if let Ok(mut g) = self_holder.lock() {
        *g = obj;
    }
    obj
}
