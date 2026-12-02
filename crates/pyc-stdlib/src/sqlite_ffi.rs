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

#[allow(unsafe_code)]
mod raw {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::sync::OnceLock;

    use super::{QueryResult, SqlError, SqlVal};

    pub(super) const SQLITE_OK: c_int = 0;
    pub(super) const SQLITE_INTERNAL: c_int = 2;
    pub(super) const SQLITE_NOMEM: c_int = 7;
    pub(super) const SQLITE_CORRUPT: c_int = 11;
    pub(super) const SQLITE_CONSTRAINT: c_int = 19;
    pub(super) const SQLITE_MISMATCH: c_int = 20;
    pub(super) const SQLITE_MISUSE: c_int = 21;
    pub(super) const SQLITE_RANGE: c_int = 25;
    pub(super) const SQLITE_NOTADB: c_int = 26;
    pub(super) const SQLITE_ROW: c_int = 100;
    pub(super) const SQLITE_DONE: c_int = 101;

    pub(super) const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
    pub(super) const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;
    pub(super) const SQLITE_OPEN_URI: c_int = 0x0000_0040;
    pub(super) const SQLITE_OPEN_FULLMUTEX: c_int = 0x0001_0000;

    const SQLITE_INTEGER: c_int = 1;
    const SQLITE_FLOAT: c_int = 2;
    const SQLITE_TEXT: c_int = 3;
    const SQLITE_BLOB: c_int = 4;

    const SQLITE_UTF8: c_int = 1;
    const SQLITE_DETERMINISTIC: c_int = 0x0000_0800;
    const SQLITE_TRANSIENT: isize = -1;

    type FnOpenV2 =
        unsafe extern "C" fn(*const c_char, *mut *mut c_void, c_int, *const c_char) -> c_int;
    type FnCloseV2 = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnBusyTimeout = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnPrepareV2 = unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        c_int,
        *mut *mut c_void,
        *mut *const c_char,
    ) -> c_int;
    type FnStep = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnFinalize = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnBindParamCount = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnBindParamIndex = unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int;
    type FnBindNull = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnBindInt64 = unsafe extern "C" fn(*mut c_void, c_int, i64) -> c_int;
    type FnBindDouble = unsafe extern "C" fn(*mut c_void, c_int, f64) -> c_int;
    type FnBindText =
        unsafe extern "C" fn(*mut c_void, c_int, *const c_char, c_int, isize) -> c_int;
    type FnBindBlob =
        unsafe extern "C" fn(*mut c_void, c_int, *const c_void, c_int, isize) -> c_int;
    type FnColumnCount = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnColumnType = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnColumnName = unsafe extern "C" fn(*mut c_void, c_int) -> *const c_char;
    type FnColumnInt64 = unsafe extern "C" fn(*mut c_void, c_int) -> i64;
    type FnColumnDouble = unsafe extern "C" fn(*mut c_void, c_int) -> f64;
    type FnColumnText = unsafe extern "C" fn(*mut c_void, c_int) -> *const u8;
    type FnColumnBlob = unsafe extern "C" fn(*mut c_void, c_int) -> *const u8;
    type FnColumnBytes = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnChanges = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnTotalChanges = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnLastInsertRowid = unsafe extern "C" fn(*mut c_void) -> i64;
    type FnErrmsg = unsafe extern "C" fn(*mut c_void) -> *const c_char;
    type FnGetAutocommit = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnLibversion = unsafe extern "C" fn() -> *const c_char;
    type FnExec = unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        *const c_void,
        *mut c_void,
        *mut *mut c_char,
    ) -> c_int;
    type FnFree = unsafe extern "C" fn(*mut c_void);

    type UdfXFunc = unsafe extern "C" fn(*mut c_void, c_int, *mut *mut c_void);
    type UdfXFinal = unsafe extern "C" fn(*mut c_void);
    type UdfXDestroy = unsafe extern "C" fn(*mut c_void);

    type FnCreateFunctionV2 = unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        c_int,
        c_int,
        *mut c_void,
        Option<UdfXFunc>,
        Option<UdfXFunc>,
        Option<UdfXFinal>,
        Option<UdfXDestroy>,
    ) -> c_int;
    type FnUserData = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
    type FnAggContext = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
    type FnValType = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnValInt64 = unsafe extern "C" fn(*mut c_void) -> i64;
    type FnValDouble = unsafe extern "C" fn(*mut c_void) -> f64;
    type FnValText = unsafe extern "C" fn(*mut c_void) -> *const u8;
    type FnValBlob = unsafe extern "C" fn(*mut c_void) -> *const u8;
    type FnValBytes = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnResNull = unsafe extern "C" fn(*mut c_void);
    type FnResInt64 = unsafe extern "C" fn(*mut c_void, i64);
    type FnResDouble = unsafe extern "C" fn(*mut c_void, f64);
    type FnResText = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, isize);
    type FnResBlob = unsafe extern "C" fn(*mut c_void, *const c_void, c_int, isize);
    type FnResError = unsafe extern "C" fn(*mut c_void, *const c_char, c_int);

    type FnBackupInit =
        unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void, *const c_char) -> *mut c_void;
    type FnBackupStep = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnBackupFinish = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnBackupRemaining = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnBackupPagecount = unsafe extern "C" fn(*mut c_void) -> c_int;

    struct SqliteLib {
        open_v2: FnOpenV2,
        close_v2: FnCloseV2,
        busy_timeout: FnBusyTimeout,
        prepare_v2: FnPrepareV2,
        step: FnStep,
        finalize: FnFinalize,
        bind_param_count: FnBindParamCount,
        bind_param_index: FnBindParamIndex,
        bind_null: FnBindNull,
        bind_int64: FnBindInt64,
        bind_double: FnBindDouble,
        bind_text: FnBindText,
        bind_blob: FnBindBlob,
        column_count: FnColumnCount,
        column_type: FnColumnType,
        column_name: FnColumnName,
        column_int64: FnColumnInt64,
        column_double: FnColumnDouble,
        column_text: FnColumnText,
        column_blob: FnColumnBlob,
        column_bytes: FnColumnBytes,
        changes: FnChanges,
        total_changes: FnTotalChanges,
        last_insert_rowid: FnLastInsertRowid,
        errmsg: FnErrmsg,
        get_autocommit: FnGetAutocommit,
        libversion: FnLibversion,
        exec: FnExec,
        free: FnFree,
        create_function_v2: FnCreateFunctionV2,
        user_data: FnUserData,
        agg_context: FnAggContext,
        val_type: FnValType,
        val_int64: FnValInt64,
        val_double: FnValDouble,
        val_text: FnValText,
        val_blob: FnValBlob,
        val_bytes: FnValBytes,
        res_null: FnResNull,
        res_int64: FnResInt64,
        res_double: FnResDouble,
        res_text: FnResText,
        res_blob: FnResBlob,
        res_error: FnResError,
        backup_init: FnBackupInit,
        backup_step: FnBackupStep,
        backup_finish: FnBackupFinish,
        backup_remaining: FnBackupRemaining,
        backup_pagecount: FnBackupPagecount,
    }

    unsafe impl Send for SqliteLib {}
    unsafe impl Sync for SqliteLib {}

    unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
        let sym = unsafe { libc::dlsym(handle, name.as_ptr().cast::<c_char>()) };
        if sym.is_null() {
            let s = String::from_utf8_lossy(name);
            return Err(format!("missing sqlite3 symbol: {s}"));
        }
        Ok(unsafe { std::mem::transmute_copy(&sym) })
    }

    fn sqlite_lib() -> Result<&'static SqliteLib, String> {
        static LIB: OnceLock<Result<SqliteLib, String>> = OnceLock::new();
        LIB.get_or_init(|| {
            let candidates = [
                b"libsqlite3.so.0\0".as_slice(),
                b"libsqlite3.so\0".as_slice(),
            ];
            let mut handle = std::ptr::null_mut();
            for cand in candidates {
                handle = unsafe { libc::dlopen(cand.as_ptr().cast::<c_char>(), libc::RTLD_NOW) };
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                return Err("unable to load libsqlite3.so.0".to_owned());
            }
            unsafe {
                Ok(SqliteLib {
                    open_v2: load_sym(handle, b"sqlite3_open_v2\0")?,
                    close_v2: load_sym(handle, b"sqlite3_close_v2\0")?,
                    busy_timeout: load_sym(handle, b"sqlite3_busy_timeout\0")?,
                    prepare_v2: load_sym(handle, b"sqlite3_prepare_v2\0")?,
                    step: load_sym(handle, b"sqlite3_step\0")?,
                    finalize: load_sym(handle, b"sqlite3_finalize\0")?,
                    bind_param_count: load_sym(handle, b"sqlite3_bind_parameter_count\0")?,
                    bind_param_index: load_sym(handle, b"sqlite3_bind_parameter_index\0")?,
                    bind_null: load_sym(handle, b"sqlite3_bind_null\0")?,
                    bind_int64: load_sym(handle, b"sqlite3_bind_int64\0")?,
                    bind_double: load_sym(handle, b"sqlite3_bind_double\0")?,
                    bind_text: load_sym(handle, b"sqlite3_bind_text\0")?,
                    bind_blob: load_sym(handle, b"sqlite3_bind_blob\0")?,
                    column_count: load_sym(handle, b"sqlite3_column_count\0")?,
                    column_type: load_sym(handle, b"sqlite3_column_type\0")?,
                    column_name: load_sym(handle, b"sqlite3_column_name\0")?,
                    column_int64: load_sym(handle, b"sqlite3_column_int64\0")?,
                    column_double: load_sym(handle, b"sqlite3_column_double\0")?,
                    column_text: load_sym(handle, b"sqlite3_column_text\0")?,
                    column_blob: load_sym(handle, b"sqlite3_column_blob\0")?,
                    column_bytes: load_sym(handle, b"sqlite3_column_bytes\0")?,
                    changes: load_sym(handle, b"sqlite3_changes\0")?,
                    total_changes: load_sym(handle, b"sqlite3_total_changes\0")?,
                    last_insert_rowid: load_sym(handle, b"sqlite3_last_insert_rowid\0")?,
                    errmsg: load_sym(handle, b"sqlite3_errmsg\0")?,
                    get_autocommit: load_sym(handle, b"sqlite3_get_autocommit\0")?,
                    libversion: load_sym(handle, b"sqlite3_libversion\0")?,
                    exec: load_sym(handle, b"sqlite3_exec\0")?,
                    free: load_sym(handle, b"sqlite3_free\0")?,
                    create_function_v2: load_sym(handle, b"sqlite3_create_function_v2\0")?,
                    user_data: load_sym(handle, b"sqlite3_user_data\0")?,
                    agg_context: load_sym(handle, b"sqlite3_aggregate_context\0")?,
                    val_type: load_sym(handle, b"sqlite3_value_type\0")?,
                    val_int64: load_sym(handle, b"sqlite3_value_int64\0")?,
                    val_double: load_sym(handle, b"sqlite3_value_double\0")?,
                    val_text: load_sym(handle, b"sqlite3_value_text\0")?,
                    val_blob: load_sym(handle, b"sqlite3_value_blob\0")?,
                    val_bytes: load_sym(handle, b"sqlite3_value_bytes\0")?,
                    res_null: load_sym(handle, b"sqlite3_result_null\0")?,
                    res_int64: load_sym(handle, b"sqlite3_result_int64\0")?,
                    res_double: load_sym(handle, b"sqlite3_result_double\0")?,
                    res_text: load_sym(handle, b"sqlite3_result_text\0")?,
                    res_blob: load_sym(handle, b"sqlite3_result_blob\0")?,
                    res_error: load_sym(handle, b"sqlite3_result_error\0")?,
                    backup_init: load_sym(handle, b"sqlite3_backup_init\0")?,
                    backup_step: load_sym(handle, b"sqlite3_backup_step\0")?,
                    backup_finish: load_sym(handle, b"sqlite3_backup_finish\0")?,
                    backup_remaining: load_sym(handle, b"sqlite3_backup_remaining\0")?,
                    backup_pagecount: load_sym(handle, b"sqlite3_backup_pagecount\0")?,
                })
            }
        })
        .as_ref()
        .map_err(Clone::clone)
    }

    pub(super) fn libversion_string() -> String {
        let Ok(lib) = sqlite_lib() else {
            return "3.0.0".to_owned();
        };
        let p = unsafe { (lib.libversion)() };
        if p.is_null() {
            return "3.0.0".to_owned();
        }
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    pub(super) struct DbHandle {
        ptr: *mut c_void,
    }

    unsafe impl Send for DbHandle {}
    unsafe impl Sync for DbHandle {}

    impl Drop for DbHandle {
        fn drop(&mut self) {
            self.close();
        }
    }

    pub(super) enum BindParams {
        None,
        Positional(Vec<SqlVal>),
        Named(Vec<(String, SqlVal)>),
    }

    impl DbHandle {
        pub(super) fn open(path: &str, uri: bool, timeout_ms: i32) -> Result<Self, SqlError> {
            let lib = sqlite_lib().map_err(|m| SqlError {
                code: SQLITE_INTERNAL,
                message: m,
            })?;
            let cpath = CString::new(path).map_err(|_| SqlError {
                code: SQLITE_MISUSE,
                message: "database path contains NUL byte".to_owned(),
            })?;
            let mut flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;
            if uri {
                flags |= SQLITE_OPEN_URI;
            }
            let mut db: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { (lib.open_v2)(cpath.as_ptr(), &mut db, flags, std::ptr::null()) };
            if rc != SQLITE_OK {
                let msg = if !db.is_null() {
                    let e = Self::errmsg_raw(lib, db);
                    unsafe {
                        (lib.close_v2)(db);
                    }
                    e
                } else {
                    format!("sqlite3_open_v2 failed with code {rc}")
                };
                return Err(SqlError {
                    code: rc,
                    message: msg,
                });
            }
            if timeout_ms > 0 {
                unsafe {
                    (lib.busy_timeout)(db, timeout_ms);
                }
            }
            Ok(Self { ptr: db })
        }

        fn errmsg_raw(lib: &SqliteLib, db: *mut c_void) -> String {
            let p = unsafe { (lib.errmsg)(db) };
            if p.is_null() {
                "sqlite3 error".to_owned()
            } else {
                unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
            }
        }

        pub(super) fn is_open(&self) -> bool {
            !self.ptr.is_null()
        }

        pub(super) fn close(&mut self) {
            if !self.ptr.is_null() {
                if let Ok(lib) = sqlite_lib() {
                    unsafe {
                        (lib.close_v2)(self.ptr);
                    }
                }
                self.ptr = std::ptr::null_mut();
            }
        }

        pub(super) fn in_transaction(&self) -> bool {
            if self.ptr.is_null() {
                return false;
            }
            let Ok(lib) = sqlite_lib() else {
                return false;
            };
            unsafe { (lib.get_autocommit)(self.ptr) == 0 }
        }

        pub(super) fn total_changes(&self) -> i64 {
            if self.ptr.is_null() {
                return 0;
            }
            let Ok(lib) = sqlite_lib() else {
                return 0;
            };
            i64::from(unsafe { (lib.total_changes)(self.ptr) })
        }

        pub(super) fn exec_simple(&self, sql: &str) -> Result<(), SqlError> {
            if self.ptr.is_null() {
                return Err(SqlError {
                    code: SQLITE_MISUSE,
                    message: "Cannot operate on a closed database.".to_owned(),
                });
            }
            let lib = sqlite_lib().map_err(|m| SqlError {
                code: SQLITE_INTERNAL,
                message: m,
            })?;
            let csql = CString::new(sql).map_err(|_| SqlError {
                code: SQLITE_MISUSE,
                message: "SQL contains NUL byte".to_owned(),
            })?;
            let mut errmsg: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                (lib.exec)(
                    self.ptr,
                    csql.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    &mut errmsg,
                )
            };
            if rc != SQLITE_OK {
                let msg = if !errmsg.is_null() {
                    let s = unsafe { CStr::from_ptr(errmsg) }
                        .to_string_lossy()
                        .into_owned();
                    unsafe {
                        (lib.free)(errmsg.cast::<c_void>());
                    }
                    s
                } else {
                    Self::errmsg_raw(lib, self.ptr)
                };
                return Err(SqlError {
                    code: rc,
                    message: msg,
                });
            }
            Ok(())
        }

        fn bind_val(lib: &SqliteLib, stmt: *mut c_void, idx: c_int, val: &SqlVal) -> c_int {
            unsafe {
                match val {
                    SqlVal::Null => (lib.bind_null)(stmt, idx),
                    SqlVal::Int(n) => (lib.bind_int64)(stmt, idx, *n),
                    SqlVal::Float(f) => (lib.bind_double)(stmt, idx, *f),
                    SqlVal::Text(s) => (lib.bind_text)(
                        stmt,
                        idx,
                        s.as_ptr().cast::<c_char>(),
                        s.len() as c_int,
                        SQLITE_TRANSIENT,
                    ),
                    SqlVal::Blob(b) => (lib.bind_blob)(
                        stmt,
                        idx,
                        b.as_ptr().cast::<c_void>(),
                        b.len() as c_int,
                        SQLITE_TRANSIENT,
                    ),
                }
            }
        }

        pub(super) fn execute_one(
            &self,
            sql: &str,
            params: &BindParams,
        ) -> Result<QueryResult, SqlError> {
            if self.ptr.is_null() {
                return Err(SqlError {
                    code: SQLITE_MISUSE,
                    message: "Cannot operate on a closed database.".to_owned(),
                });
            }
            let lib = sqlite_lib().map_err(|m| SqlError {
                code: SQLITE_INTERNAL,
                message: m,
            })?;
            let csql = CString::new(sql).map_err(|_| SqlError {
                code: SQLITE_MISUSE,
                message: "the query contains a null character".to_owned(),
            })?;
            let mut stmt: *mut c_void = std::ptr::null_mut();
            let mut tail: *const c_char = std::ptr::null();
            let rc = unsafe { (lib.prepare_v2)(self.ptr, csql.as_ptr(), -1, &mut stmt, &mut tail) };
            if rc != SQLITE_OK {
                return Err(SqlError {
                    code: rc,
                    message: Self::errmsg_raw(lib, self.ptr),
                });
            }
            if stmt.is_null() {
                return Ok(QueryResult {
                    columns: Vec::new(),
                    rows: Vec::new(),
                    changes: -1,
                    last_rowid: 0,
                    is_select: false,
                });
            }
            // Reject multiple statements in execute() (CPython raises ProgrammingError).
            if !tail.is_null() {
                let rem = unsafe { CStr::from_ptr(tail) }.to_string_lossy();
                let rem_clean = rem
                    .lines()
                    .map(|l| l.split("--").next().unwrap_or(""))
                    .collect::<String>();
                if !rem_clean.trim().is_empty() {
                    unsafe {
                        (lib.finalize)(stmt);
                    }
                    return Err(SqlError {
                        code: SQLITE_MISUSE,
                        message: "You can only execute one statement at a time.".to_owned(),
                    });
                }
            }

            let param_count = unsafe { (lib.bind_param_count)(stmt) };
            match params {
                BindParams::None => {
                    if param_count > 0 {
                        unsafe {
                            (lib.finalize)(stmt);
                        }
                        return Err(SqlError {
                            code: SQLITE_MISUSE,
                            message: format!(
                                "Incorrect number of bindings supplied. The current statement uses {param_count}, and there are 0 supplied."
                            ),
                        });
                    }
                }
                BindParams::Positional(vals) => {
                    if vals.len() as c_int != param_count {
                        unsafe {
                            (lib.finalize)(stmt);
                        }
                        return Err(SqlError {
                            code: SQLITE_MISUSE,
                            message: format!(
                                "Incorrect number of bindings supplied. The current statement uses {param_count}, and there are {} supplied.",
                                vals.len()
                            ),
                        });
                    }
                    for (i, v) in vals.iter().enumerate() {
                        let brc = Self::bind_val(lib, stmt, (i + 1) as c_int, v);
                        if brc != SQLITE_OK {
                            let msg = Self::errmsg_raw(lib, self.ptr);
                            unsafe {
                                (lib.finalize)(stmt);
                            }
                            return Err(SqlError {
                                code: brc,
                                message: msg,
                            });
                        }
                    }
                }
                BindParams::Named(pairs) => {
                    for (k, v) in pairs {
                        let mut idx = 0;
                        let candidates =
                            [format!(":{k}"), format!("@{k}"), format!("${k}"), k.clone()];
                        for cand in candidates {
                            if let Ok(cname) = CString::new(cand) {
                                let found = unsafe { (lib.bind_param_index)(stmt, cname.as_ptr()) };
                                if found > 0 {
                                    idx = found;
                                    break;
                                }
                            }
                        }
                        if idx > 0 {
                            let brc = Self::bind_val(lib, stmt, idx, v);
                            if brc != SQLITE_OK {
                                let msg = Self::errmsg_raw(lib, self.ptr);
                                unsafe {
                                    (lib.finalize)(stmt);
                                }
                                return Err(SqlError {
                                    code: brc,
                                    message: msg,
                                });
                            }
                        }
                    }
                }
            }

            let col_count = unsafe { (lib.column_count)(stmt) };
            let mut columns = Vec::with_capacity(col_count.max(0) as usize);
            for c in 0..col_count {
                let p = unsafe { (lib.column_name)(stmt, c) };
                let name = if p.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
                };
                columns.push(name);
            }

            let mut rows = Vec::new();
            loop {
                let step_rc = unsafe { (lib.step)(stmt) };
                if step_rc == SQLITE_ROW {
                    let mut row = Vec::with_capacity(col_count.max(0) as usize);
                    for c in 0..col_count {
                        let ty = unsafe { (lib.column_type)(stmt, c) };
                        let v = match ty {
                            SQLITE_INTEGER => SqlVal::Int(unsafe { (lib.column_int64)(stmt, c) }),
                            SQLITE_FLOAT => SqlVal::Float(unsafe { (lib.column_double)(stmt, c) }),
                            SQLITE_TEXT => {
                                let p = unsafe { (lib.column_text)(stmt, c) };
                                let len = unsafe { (lib.column_bytes)(stmt, c) }.max(0) as usize;
                                if p.is_null() || len == 0 {
                                    SqlVal::Text(String::new())
                                } else {
                                    let sl = unsafe { std::slice::from_raw_parts(p, len) };
                                    SqlVal::Text(String::from_utf8_lossy(sl).into_owned())
                                }
                            }
                            SQLITE_BLOB => {
                                let p = unsafe { (lib.column_blob)(stmt, c) };
                                let len = unsafe { (lib.column_bytes)(stmt, c) }.max(0) as usize;
                                if p.is_null() || len == 0 {
                                    SqlVal::Blob(Vec::new())
                                } else {
                                    let sl = unsafe { std::slice::from_raw_parts(p, len) };
                                    SqlVal::Blob(sl.to_vec())
                                }
                            }
                            _ => SqlVal::Null,
                        };
                        row.push(v);
                    }
                    rows.push(row);
                } else if step_rc == SQLITE_DONE {
                    break;
                } else {
                    let msg = Self::errmsg_raw(lib, self.ptr);
                    unsafe {
                        (lib.finalize)(stmt);
                    }
                    return Err(SqlError {
                        code: step_rc,
                        message: msg,
                    });
                }
            }

            let fin_rc = unsafe { (lib.finalize)(stmt) };
            if fin_rc != SQLITE_OK {
                return Err(SqlError {
                    code: fin_rc,
                    message: Self::errmsg_raw(lib, self.ptr),
                });
            }

            let is_select = col_count > 0;
            let changes = if is_select {
                -1
            } else {
                i64::from(unsafe { (lib.changes)(self.ptr) })
            };
            let last_rowid = unsafe { (lib.last_insert_rowid)(self.ptr) };
            Ok(QueryResult {
                columns,
                rows,
                changes,
                last_rowid,
                is_select,
            })
        }

        pub(super) fn register_scalar(
            &self,
            name: &str,
            narg: i32,
            deterministic: bool,
            cb: Option<ScalarCallback>,
        ) -> Result<(), SqlError> {
            if self.ptr.is_null() {
                return Err(SqlError {
                    code: SQLITE_MISUSE,
                    message: "Cannot operate on a closed database.".to_owned(),
                });
            }
            let lib = sqlite_lib().map_err(|m| SqlError {
                code: SQLITE_INTERNAL,
                message: m,
            })?;
            let cname = CString::new(name).map_err(|_| SqlError {
                code: SQLITE_MISUSE,
                message: "function name contains NUL byte".to_owned(),
            })?;
            let mut enc = SQLITE_UTF8;
            if deterministic {
                enc |= SQLITE_DETERMINISTIC;
            }
            if let Some(func_box) = cb {
                let raw_ptr =
                    Box::into_raw(Box::new(ScalarUdf { func: func_box })).cast::<c_void>();
                let rc = unsafe {
                    (lib.create_function_v2)(
                        self.ptr,
                        cname.as_ptr(),
                        narg,
                        enc,
                        raw_ptr,
                        Some(scalar_trampoline),
                        None,
                        None,
                        Some(scalar_destroy),
                    )
                };
                if rc != SQLITE_OK {
                    return Err(SqlError {
                        code: rc,
                        message: Self::errmsg_raw(lib, self.ptr),
                    });
                }
            } else {
                let rc = unsafe {
                    (lib.create_function_v2)(
                        self.ptr,
                        cname.as_ptr(),
                        narg,
                        enc,
                        std::ptr::null_mut(),
                        None,
                        None,
                        None,
                        None,
                    )
                };
                if rc != SQLITE_OK {
                    return Err(SqlError {
                        code: rc,
                        message: Self::errmsg_raw(lib, self.ptr),
                    });
                }
            }
            Ok(())
        }

        pub(super) fn register_aggregate(
            &self,
            name: &str,
            narg: i32,
            step_cb: AggStepCallback,
            final_cb: AggFinalCallback,
        ) -> Result<(), SqlError> {
            if self.ptr.is_null() {
                return Err(SqlError {
                    code: SQLITE_MISUSE,
                    message: "Cannot operate on a closed database.".to_owned(),
                });
            }
            let lib = sqlite_lib().map_err(|m| SqlError {
                code: SQLITE_INTERNAL,
                message: m,
            })?;
            let cname = CString::new(name).map_err(|_| SqlError {
                code: SQLITE_MISUSE,
                message: "aggregate name contains NUL byte".to_owned(),
            })?;
            let raw_ptr = Box::into_raw(Box::new(AggUdf {
                step: step_cb,
                finalize: final_cb,
            }))
            .cast::<c_void>();
            let rc = unsafe {
                (lib.create_function_v2)(
                    self.ptr,
                    cname.as_ptr(),
                    narg,
                    SQLITE_UTF8,
                    raw_ptr,
                    None,
                    Some(agg_step_trampoline),
                    Some(agg_final_trampoline),
                    Some(agg_destroy),
                )
            };
            if rc != SQLITE_OK {
                return Err(SqlError {
                    code: rc,
                    message: Self::errmsg_raw(lib, self.ptr),
                });
            }
            Ok(())
        }

        pub(super) fn backup_to<F>(
            &self,
            target: &DbHandle,
            src_name: &str,
            pages: i32,
            sleep_secs: f64,
            mut progress: Option<F>,
        ) -> Result<(), SqlError>
        where
            F: FnMut(i32, i32, i32) -> Result<(), String>,
        {
            if self.ptr.is_null() || target.ptr.is_null() {
                return Err(SqlError {
                    code: SQLITE_MISUSE,
                    message: "Cannot operate on a closed database.".to_owned(),
                });
            }
            let lib = sqlite_lib().map_err(|m| SqlError {
                code: SQLITE_INTERNAL,
                message: m,
            })?;
            let cname = CString::new(src_name).map_err(|_| SqlError {
                code: SQLITE_MISUSE,
                message: "database name contains NUL byte".to_owned(),
            })?;
            let cmain = CString::new("main").map_err(|_| SqlError {
                code: SQLITE_MISUSE,
                message: "invalid name".to_owned(),
            })?;
            let b =
                unsafe { (lib.backup_init)(target.ptr, cmain.as_ptr(), self.ptr, cname.as_ptr()) };
            if b.is_null() {
                return Err(SqlError {
                    code: SQLITE_MISUSE,
                    message: Self::errmsg_raw(lib, target.ptr),
                });
            }
            let step_pages = if pages == 0 { -1 } else { pages };
            let mut final_err: Option<SqlError> = None;
            loop {
                let rc = unsafe { (lib.backup_step)(b, step_pages) };
                if let Some(ref mut cb) = progress {
                    let rem = unsafe { (lib.backup_remaining)(b) };
                    let tot = unsafe { (lib.backup_pagecount)(b) };
                    if let Err(e) = cb(rc, rem, tot) {
                        final_err = Some(SqlError {
                            code: SQLITE_MISUSE,
                            message: e,
                        });
                        break;
                    }
                }
                if rc == SQLITE_DONE {
                    break;
                }
                if rc == SQLITE_OK || rc == 5 || rc == 6 {
                    if (rc == 5 || rc == 6) && sleep_secs > 0.0 {
                        std::thread::sleep(std::time::Duration::from_secs_f64(sleep_secs));
                    }
                    continue;
                }
                final_err = Some(SqlError {
                    code: rc,
                    message: Self::errmsg_raw(lib, target.ptr),
                });
                break;
            }
            let fin_rc = unsafe { (lib.backup_finish)(b) };
            if let Some(err) = final_err {
                return Err(err);
            }
            if fin_rc != SQLITE_OK {
                return Err(SqlError {
                    code: fin_rc,
                    message: Self::errmsg_raw(lib, target.ptr),
                });
            }
            Ok(())
        }
    }

    pub(super) type ScalarCallback = Box<dyn Fn(&[SqlVal]) -> Result<SqlVal, String> + Send + Sync>;
    pub(super) type AggStepCallback =
        Box<dyn Fn(&mut Option<u64>, &[SqlVal]) -> Result<(), String> + Send + Sync>;
    pub(super) type AggFinalCallback =
        Box<dyn Fn(Option<u64>) -> Result<SqlVal, String> + Send + Sync>;

    struct ScalarUdf {
        func: ScalarCallback,
    }

    struct AggUdf {
        step: AggStepCallback,
        finalize: AggFinalCallback,
    }

    #[repr(C)]
    struct AggSlot {
        initialized: u8,
        val_bits: u64,
    }

    unsafe fn decode_args(lib: &SqliteLib, argc: c_int, argv: *mut *mut c_void) -> Vec<SqlVal> {
        let mut out = Vec::with_capacity(argc.max(0) as usize);
        for i in 0..argc {
            let vptr = unsafe { *argv.offset(i as isize) };
            let ty = unsafe { (lib.val_type)(vptr) };
            let val = match ty {
                SQLITE_INTEGER => SqlVal::Int(unsafe { (lib.val_int64)(vptr) }),
                SQLITE_FLOAT => SqlVal::Float(unsafe { (lib.val_double)(vptr) }),
                SQLITE_TEXT => {
                    let p = unsafe { (lib.val_text)(vptr) };
                    let len = unsafe { (lib.val_bytes)(vptr) }.max(0) as usize;
                    if p.is_null() || len == 0 {
                        SqlVal::Text(String::new())
                    } else {
                        let sl = unsafe { std::slice::from_raw_parts(p, len) };
                        SqlVal::Text(String::from_utf8_lossy(sl).into_owned())
                    }
                }
                SQLITE_BLOB => {
                    let p = unsafe { (lib.val_blob)(vptr) };
                    let len = unsafe { (lib.val_bytes)(vptr) }.max(0) as usize;
                    if p.is_null() || len == 0 {
                        SqlVal::Blob(Vec::new())
                    } else {
                        let sl = unsafe { std::slice::from_raw_parts(p, len) };
                        SqlVal::Blob(sl.to_vec())
                    }
                }
                _ => SqlVal::Null,
            };
            out.push(val);
        }
        out
    }

    unsafe fn set_result(lib: &SqliteLib, ctx: *mut c_void, val: &SqlVal) {
        unsafe {
            match val {
                SqlVal::Null => (lib.res_null)(ctx),
                SqlVal::Int(n) => (lib.res_int64)(ctx, *n),
                SqlVal::Float(f) => (lib.res_double)(ctx, *f),
                SqlVal::Text(s) => (lib.res_text)(
                    ctx,
                    s.as_ptr().cast::<c_char>(),
                    s.len() as c_int,
                    SQLITE_TRANSIENT,
                ),
                SqlVal::Blob(b) => (lib.res_blob)(
                    ctx,
                    b.as_ptr().cast::<c_void>(),
                    b.len() as c_int,
                    SQLITE_TRANSIENT,
                ),
            }
        }
    }

    unsafe fn set_error(lib: &SqliteLib, ctx: *mut c_void, msg: &str) {
        unsafe {
            (lib.res_error)(ctx, msg.as_ptr().cast::<c_char>(), msg.len() as c_int);
        }
    }

    unsafe extern "C" fn scalar_trampoline(ctx: *mut c_void, argc: c_int, argv: *mut *mut c_void) {
        let Ok(lib) = sqlite_lib() else {
            return;
        };
        let ud = unsafe { (lib.user_data)(ctx) };
        if ud.is_null() {
            return;
        }
        let udf = unsafe { &*(ud.cast::<ScalarUdf>()) };
        let args = unsafe { decode_args(lib, argc, argv) };
        match (udf.func)(&args) {
            Ok(v) => unsafe { set_result(lib, ctx, &v) },
            Err(e) => unsafe { set_error(lib, ctx, &e) },
        }
    }

    unsafe extern "C" fn scalar_destroy(ptr: *mut c_void) {
        if !ptr.is_null() {
            unsafe {
                drop(Box::from_raw(ptr.cast::<ScalarUdf>()));
            }
        }
    }

    unsafe extern "C" fn agg_step_trampoline(
        ctx: *mut c_void,
        argc: c_int,
        argv: *mut *mut c_void,
    ) {
        let Ok(lib) = sqlite_lib() else {
            return;
        };
        let ud = unsafe { (lib.user_data)(ctx) };
        if ud.is_null() {
            return;
        }
        let udf = unsafe { &*(ud.cast::<AggUdf>()) };
        let slot_ptr = unsafe {
            (lib.agg_context)(ctx, std::mem::size_of::<AggSlot>() as c_int).cast::<AggSlot>()
        };
        if slot_ptr.is_null() {
            return;
        }
        let slot = unsafe { &mut *slot_ptr };
        let mut cur = if slot.initialized != 0 {
            Some(slot.val_bits)
        } else {
            None
        };
        let args = unsafe { decode_args(lib, argc, argv) };
        match (udf.step)(&mut cur, &args) {
            Ok(()) => {
                if let Some(bits) = cur {
                    slot.initialized = 1;
                    slot.val_bits = bits;
                }
            }
            Err(e) => unsafe { set_error(lib, ctx, &e) },
        }
    }

    unsafe extern "C" fn agg_final_trampoline(ctx: *mut c_void) {
        let Ok(lib) = sqlite_lib() else {
            return;
        };
        let ud = unsafe { (lib.user_data)(ctx) };
        if ud.is_null() {
            return;
        }
        let udf = unsafe { &*(ud.cast::<AggUdf>()) };
        let slot_ptr = unsafe { (lib.agg_context)(ctx, 0).cast::<AggSlot>() };
        let cur = if !slot_ptr.is_null() {
            let slot = unsafe { &mut *slot_ptr };
            if slot.initialized != 0 {
                slot.initialized = 0;
                Some(slot.val_bits)
            } else {
                None
            }
        } else {
            None
        };
        match (udf.finalize)(cur) {
            Ok(v) => unsafe { set_result(lib, ctx, &v) },
            Err(e) => unsafe { set_error(lib, ctx, &e) },
        }
    }

    unsafe extern "C" fn agg_destroy(ptr: *mut c_void) {
        if !ptr.is_null() {
            unsafe {
                drop(Box::from_raw(ptr.cast::<AggUdf>()));
            }
        }
    }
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

fn make_cursor_obj(conn: Arc<ConnPayload>, conn_val: PyVal) -> PyVal {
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

fn make_conn_obj(db: raw::DbHandle, isolation_level: Option<String>) -> PyVal {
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
