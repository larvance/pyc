//! Phase 33 `sqlite3` / `_sqlite3` DB-API 2.0 implementation backed by dynamic `libsqlite3.so.0` FFI.
//!
//! All `unsafe` C ABI interaction is strictly isolated inside `mod raw`. The DB-API 2.0
//! `Connection`, `Cursor`, `Row`, parameter binding, transaction semantics, UDFs, and backup logic
//! are pure safe Rust.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use pyc_rt::fmt;
use pyc_rt::heap::{PyObject, dec_ref, inc_ref, with_rt};
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::{
    as_bytes_exact, as_i64 as as_int_exact, as_str_exact, ensure_exc_subclass, extract_payload,
    is_stop_iteration_exc, kw_get, make_fn, make_module, make_native_obj_with, py_bytes_val,
    py_int_val, py_list_val, py_str_val, py_tuple_val, py_type_name, raise_exc,
};

mod connection;
mod cursor;
#[allow(unsafe_code)]
mod raw;

#[allow(unused_imports)]
use connection::*;
#[allow(unused_imports)]
use cursor::*;

#[derive(Clone, Debug)]
enum SqlVal {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Blob(Vec<u8>),
}

#[derive(Clone, Debug)]
struct SqlError {
    code: i32,
    message: String,
}

#[derive(Clone, Debug)]
struct QueryResult {
    columns: Vec<String>,
    rows: Vec<Vec<SqlVal>>,
    changes: i64,
    last_rowid: i64,
    is_select: bool,
}

// =========================================================================
// Pure-Safe DB-API 2.0 Python Layer
// =========================================================================

fn register_sqlite_exceptions() -> Vec<(String, PyVal)> {
    let err = ensure_exc_subclass("Error", "Exception");
    let warn = ensure_exc_subclass("Warning", "Exception");
    let iface = ensure_exc_subclass("InterfaceError", "Error");
    let db_err = ensure_exc_subclass("DatabaseError", "Error");
    let internal = ensure_exc_subclass("InternalError", "DatabaseError");
    let op_err = ensure_exc_subclass("OperationalError", "DatabaseError");
    let prog_err = ensure_exc_subclass("ProgrammingError", "DatabaseError");
    let integ_err = ensure_exc_subclass("IntegrityError", "DatabaseError");
    let data_err = ensure_exc_subclass("DataError", "DatabaseError");
    let not_sup = ensure_exc_subclass("NotSupportedError", "DatabaseError");
    vec![
        ("Error".to_owned(), err),
        ("Warning".to_owned(), warn),
        ("InterfaceError".to_owned(), iface),
        ("DatabaseError".to_owned(), db_err),
        ("InternalError".to_owned(), internal),
        ("OperationalError".to_owned(), op_err),
        ("ProgrammingError".to_owned(), prog_err),
        ("IntegrityError".to_owned(), integ_err),
        ("DataError".to_owned(), data_err),
        ("NotSupportedError".to_owned(), not_sup),
    ]
}

fn raise_sql_error(err: SqlError) -> PyVal {
    let kind = match err.code {
        raw::SQLITE_CONSTRAINT => "IntegrityError",
        raw::SQLITE_MISUSE | raw::SQLITE_RANGE => "ProgrammingError",
        raw::SQLITE_MISMATCH => "InterfaceError",
        raw::SQLITE_INTERNAL => "InternalError",
        raw::SQLITE_NOMEM => "MemoryError",
        raw::SQLITE_CORRUPT | raw::SQLITE_NOTADB => "DatabaseError",
        _ => "OperationalError",
    };
    raise_exc(kind, err.message)
}

fn py_to_sql(v: PyVal) -> Result<SqlVal, String> {
    if v.is_none() {
        return Ok(SqlVal::Null);
    }
    if let Some(b) = v.as_bool() {
        return Ok(SqlVal::Int(if b { 1 } else { 0 }));
    }
    if let Some(n) = as_int_exact(v) {
        return Ok(SqlVal::Int(n));
    }
    if let Some(f) = v.as_float() {
        return Ok(SqlVal::Float(f));
    }
    if let Some(s) = as_str_exact(v) {
        return Ok(SqlVal::Text(s));
    }
    if let Some(b) = as_bytes_exact(v) {
        return Ok(SqlVal::Blob(b));
    }
    Err(format!(
        "Error binding parameter: type '{}' is not supported",
        py_type_name(v)
    ))
}

fn sql_to_py(v: &SqlVal) -> PyVal {
    match v {
        SqlVal::Null => PyVal::NONE,
        SqlVal::Int(n) => py_int_val(*n),
        SqlVal::Float(f) => PyVal::from_float(*f),
        SqlVal::Text(s) => py_str_val(s.clone()),
        SqlVal::Blob(b) => py_bytes_val(b.clone()),
    }
}

fn extract_bind_params(val: PyVal) -> Result<raw::BindParams, String> {
    if val.is_none() {
        return Ok(raw::BindParams::None);
    }
    // Dict -> named parameters
    if let Some(oid) = val.as_obj() {
        let dict_pairs = with_rt(|_rt| {
            pyc_rt::arena::with_obj(oid, |o| match o {
                PyObject::Dict(d) => {
                    let mut pairs = Vec::with_capacity(d.len());
                    for (k, v) in d.iter_pairs() {
                        pairs.push((k, v));
                    }
                    Some(pairs)
                }
                _ => None,
            })
            .flatten()
        });
        if let Some(pairs) = dict_pairs {
            let mut named = Vec::with_capacity(pairs.len());
            for (k, v) in pairs {
                let ks = as_str_exact(k)
                    .ok_or_else(|| "Binding parameter name must be str".to_owned())?;
                named.push((ks, py_to_sql(v)?));
            }
            return Ok(raw::BindParams::Named(named));
        }
    }
    // Sequence / iterable -> positional parameters
    if as_str_exact(val).is_some() || as_bytes_exact(val).is_some() {
        return Err("parameters are of unsupported type".to_owned());
    }
    let it = ops::py_get_iter(val);
    if ops::has_exc() {
        ops::clear_exc();
        return Err("parameters are of unsupported type".to_owned());
    }
    let mut pos = Vec::new();
    loop {
        let item = ops::py_iter_next(it);
        if ops::has_exc() {
            if is_stop_iteration_exc() {
                ops::clear_exc();
                break;
            }
            ops::clear_exc();
            return Err("error iterating parameters".to_owned());
        }
        if item == PyVal::STOP_ITER {
            break;
        }
        pos.push(py_to_sql(item)?);
    }
    Ok(raw::BindParams::Positional(pos))
}

/// Checks whether `sql` is a DML statement that triggers CPython's implicit `BEGIN` under
/// non-`None` `isolation_level`.
fn is_dml_statement(sql: &str) -> bool {
    let mut s = sql.trim_start();
    loop {
        if let Some(rest) = s.strip_prefix("--") {
            s = rest
                .split_once('\n')
                .map_or("", |(_, tail)| tail)
                .trim_start();
        } else if let Some(rest) = s.strip_prefix("/*") {
            s = rest
                .split_once("*/")
                .map_or("", |(_, tail)| tail)
                .trim_start();
        } else {
            break;
        }
    }
    let first: String = s
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect::<String>()
        .to_ascii_uppercase();
    matches!(first.as_str(), "INSERT" | "UPDATE" | "DELETE" | "REPLACE")
}

struct ConnInner {
    db: raw::DbHandle,
    /// `None` means autocommit; `Some("")` means `BEGIN`; `Some("DEFERRED"|"IMMEDIATE"|"EXCLUSIVE")`.
    isolation_level: Option<String>,
    row_factory: PyVal,
    /// Keeps Python UDF callables alive for the lifetime of the connection.
    udf_refs: Vec<PyVal>,
}

impl Drop for ConnInner {
    fn drop(&mut self) {
        self.db.close();
        for v in self.udf_refs.drain(..) {
            dec_ref(v);
        }
        if !self.row_factory.is_none() {
            dec_ref(self.row_factory);
            self.row_factory = PyVal::NONE;
        }
    }
}

struct ConnPayload {
    inner: Mutex<ConnInner>,
}

struct CursorState {
    columns: Vec<String>,
    rows: Vec<Vec<SqlVal>>,
    pos: usize,
    rowcount: i64,
    lastrowid: i64,
    arraysize: usize,
    row_factory: Option<PyVal>,
    closed: bool,
    has_description: bool,
}

impl Drop for CursorState {
    fn drop(&mut self) {
        if let Some(rf) = self.row_factory.take()
            && !rf.is_none()
        {
            dec_ref(rf);
        }
    }
}

struct CursorPayload {
    conn: Arc<ConnPayload>,
    conn_val: PyVal,
    state: Mutex<CursorState>,
}

impl Drop for CursorPayload {
    fn drop(&mut self) {
        if !self.conn_val.is_none() {
            dec_ref(self.conn_val);
        }
    }
}

struct RowData {
    columns: Vec<String>,
    lower_map: HashMap<String, usize>,
    values: Vec<PyVal>,
}

impl Drop for RowData {
    fn drop(&mut self) {
        for v in self.values.drain(..) {
            dec_ref(v);
        }
    }
}

fn make_row_obj(columns: Vec<String>, values: Vec<PyVal>) -> PyVal {
    for &v in &values {
        inc_ref(v);
    }
    let mut lower_map = HashMap::with_capacity(columns.len());
    for (i, c) in columns.iter().enumerate() {
        lower_map.entry(c.to_ascii_lowercase()).or_insert(i);
    }
    let data = Arc::new(RowData {
        columns,
        lower_map,
        values,
    });
    let d_get = Arc::clone(&data);
    let d_len = Arc::clone(&data);
    let d_iter = Arc::clone(&data);
    let d_keys = Arc::clone(&data);
    let d_eq = Arc::clone(&data);
    let d_repr = Arc::clone(&data);

    let attrs = vec![
        (
            "__getitem__".to_owned(),
            make_fn("Row.__getitem__", move |args, _| {
                let key = args.first().copied().unwrap_or(PyVal::NONE);
                if let Some(s) = as_str_exact(key) {
                    if let Some(&idx) = d_get.lower_map.get(&s.to_ascii_lowercase()) {
                        return d_get.values.get(idx).copied().unwrap_or(PyVal::NONE);
                    }
                    return raise_exc("IndexError", "No item with that key");
                }
                if let Some(mut idx) = as_int_exact(key) {
                    let n = d_get.values.len() as i64;
                    if idx < 0 {
                        idx += n;
                    }
                    if idx < 0 || idx >= n {
                        return raise_exc("IndexError", "Index out of range");
                    }
                    return d_get.values[idx as usize];
                }
                // Slice support via tuple slicing
                let tup = py_tuple_val(d_get.values.clone());
                ops::py_getitem(tup, key)
            }),
        ),
        (
            "__len__".to_owned(),
            make_fn("Row.__len__", move |_, _| {
                py_int_val(d_len.values.len() as i64)
            }),
        ),
        (
            "__iter__".to_owned(),
            make_fn("Row.__iter__", move |_, _| {
                let tup = py_tuple_val(d_iter.values.clone());
                ops::py_get_iter(tup)
            }),
        ),
        (
            "keys".to_owned(),
            make_fn("Row.keys", move |_, _| {
                py_list_val(
                    d_keys
                        .columns
                        .iter()
                        .map(|c| py_str_val(c.clone()))
                        .collect(),
                )
            }),
        ),
        (
            "__eq__".to_owned(),
            make_fn("Row.__eq__", move |args, _| {
                let other = args.first().copied().unwrap_or(PyVal::NONE);
                let Some(od) = extract_payload::<Arc<RowData>>(other) else {
                    return PyVal::FALSE;
                };
                if d_eq.columns != od.columns || d_eq.values.len() != od.values.len() {
                    return PyVal::FALSE;
                }
                for (a, b) in d_eq.values.iter().zip(od.values.iter()) {
                    if !ops::py_eq(*a, *b) {
                        return PyVal::FALSE;
                    }
                }
                PyVal::TRUE
            }),
        ),
        (
            "__repr__".to_owned(),
            make_fn("Row.__repr__", move |_, _| {
                let _ = &d_repr;
                py_str_val("<sqlite3.Row object>")
            }),
        ),
    ];
    make_native_obj_with("sqlite3.Row", attrs, data)
}

fn make_row_class() -> PyVal {
    let call_fn = make_fn("Row", |args, _| {
        let cur = args.first().copied().unwrap_or(PyVal::NONE);
        let row_val = args.get(1).copied().unwrap_or(PyVal::NONE);
        let mut columns = Vec::new();
        if let Some(cp) = extract_payload::<Arc<CursorPayload>>(cur) {
            if let Ok(st) = cp.state.lock() {
                columns = st.columns.clone();
            }
        } else {
            let desc = ops::py_getattr(cur, "description");
            if !ops::has_exc() && !desc.is_none() {
                let it = ops::py_get_iter(desc);
                if !ops::has_exc() {
                    loop {
                        let item = ops::py_iter_next(it);
                        if ops::has_exc() {
                            ops::clear_exc();
                            break;
                        }
                        if item == PyVal::STOP_ITER {
                            break;
                        }
                        let name_val = ops::py_getitem(item, py_int_val(0));
                        if ops::has_exc() {
                            ops::clear_exc();
                        } else if let Some(s) = as_str_exact(name_val) {
                            columns.push(s);
                        }
                    }
                } else {
                    ops::clear_exc();
                }
            } else {
                ops::clear_exc();
            }
        }
        let mut vals = Vec::new();
        let it = ops::py_get_iter(row_val);
        if ops::has_exc() {
            return PyVal::NONE;
        }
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
            vals.push(item);
        }
        make_row_obj(columns, vals)
    });
    make_native_obj_with(
        "type",
        vec![
            ("__name__".to_owned(), py_str_val("Row")),
            ("__call__".to_owned(), call_fn),
        ],
        (),
    )
}

fn begin_if_needed(inner: &ConnInner, sql: &str) -> Result<(), SqlError> {
    if let Some(ref iso) = inner.isolation_level
        && !inner.db.in_transaction()
        && is_dml_statement(sql)
    {
        let begin_sql = if iso.is_empty() {
            "BEGIN".to_owned()
        } else {
            format!("BEGIN {iso}")
        };
        inner.db.exec_simple(&begin_sql)?;
    }
    Ok(())
}

fn format_row_for_cursor(cur_obj: PyVal, cp: &CursorPayload, raw_row: &[SqlVal]) -> PyVal {
    let tup = py_tuple_val(raw_row.iter().map(sql_to_py).collect());
    let factory = {
        let cur_rf = cp.state.lock().ok().and_then(|st| st.row_factory);
        match cur_rf {
            Some(v) => v,
            None => cp
                .conn
                .inner
                .lock()
                .map(|c| c.row_factory)
                .unwrap_or(PyVal::NONE),
        }
    };
    if factory.is_none() {
        tup
    } else {
        ops::call_value(factory, &[cur_obj, tup], &[])
    }
}

pub(crate) fn build_sqlite3_module(mod_name: &str) -> PyVal {
    let mut attrs = register_sqlite_exceptions();
    let ver = raw::libversion_string();
    let ver_info: Vec<PyVal> = ver
        .split('.')
        .take(3)
        .map(|p| py_int_val(p.parse::<i64>().unwrap_or(0)))
        .collect();

    attrs.push(("sqlite_version".to_owned(), py_str_val(ver)));
    attrs.push(("sqlite_version_info".to_owned(), py_tuple_val(ver_info)));
    attrs.push(("apilevel".to_owned(), py_str_val("2.0")));
    attrs.push(("paramstyle".to_owned(), py_str_val("qmark")));
    attrs.push(("threadsafety".to_owned(), py_int_val(3)));
    attrs.push(("Row".to_owned(), make_row_class()));

    attrs.push((
        "connect".to_owned(),
        make_fn("sqlite3.connect", |args, kwargs| {
            let db_val = args
                .first()
                .copied()
                .or_else(|| kw_get(kwargs, "database"))
                .unwrap_or(PyVal::NONE);
            let path = if let Some(s) = as_str_exact(db_val) {
                s
            } else {
                // Accept pathlib.Path / os.PathLike via __fspath__
                let fsp = ops::py_getattr(db_val, "__fspath__");
                if !ops::has_exc() {
                    let res = ops::call_value(fsp, &[], &[]);
                    if !ops::has_exc() {
                        as_str_exact(res).unwrap_or_default()
                    } else {
                        return PyVal::NONE;
                    }
                } else {
                    ops::clear_exc();
                    return raise_exc("TypeError", "connect() database must be str or PathLike");
                }
            };
            let timeout = kw_get(kwargs, "timeout")
                .or_else(|| args.get(1).copied())
                .and_then(|v| v.as_float().or_else(|| as_int_exact(v).map(|n| n as f64)))
                .unwrap_or(5.0);
            let uri = kw_get(kwargs, "uri").map(ops::py_truthy).unwrap_or(false);
            let isolation_level =
                match kw_get(kwargs, "isolation_level").or_else(|| args.get(3).copied()) {
                    None => Some(String::new()),
                    Some(v) if v.is_none() => None,
                    Some(v) => match as_str_exact(v) {
                        Some(s) => {
                            let up = s.to_ascii_uppercase();
                            if matches!(up.as_str(), "" | "DEFERRED" | "IMMEDIATE" | "EXCLUSIVE") {
                                Some(up)
                            } else {
                                return raise_exc(
                                    "ValueError",
                                    format!("invalid isolation_level: {s}"),
                                );
                            }
                        }
                        None => {
                            return raise_exc("TypeError", "isolation_level must be str or None");
                        }
                    },
                };
            let timeout_ms = (timeout * 1000.0).clamp(0.0, i32::MAX as f64) as i32;
            match raw::DbHandle::open(&path, uri, timeout_ms) {
                Ok(db) => make_conn_obj(db, isolation_level),
                Err(e) => raise_sql_error(e),
            }
        }),
    ));

    attrs.push((
        "complete_statement".to_owned(),
        make_fn("sqlite3.complete_statement", |args, _| {
            let Some(s) = args.first().and_then(|&v| as_str_exact(v)) else {
                return raise_exc("TypeError", "complete_statement() requires str");
            };
            PyVal::from_bool(s.trim_end().ends_with(';'))
        }),
    ));

    make_module(mod_name, attrs)
}
