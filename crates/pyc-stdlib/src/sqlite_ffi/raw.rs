//! Low-level FFI/OS shim submodule `raw`.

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
type FnBindText = unsafe extern "C" fn(*mut c_void, c_int, *const c_char, c_int, isize) -> c_int;
type FnBindBlob = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, c_int, isize) -> c_int;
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
                    let candidates = [format!(":{k}"), format!("@{k}"), format!("${k}"), k.clone()];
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
            let raw_ptr = Box::into_raw(Box::new(ScalarUdf { func: func_box })).cast::<c_void>();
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
        let b = unsafe { (lib.backup_init)(target.ptr, cmain.as_ptr(), self.ptr, cname.as_ptr()) };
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
pub(super) type AggFinalCallback = Box<dyn Fn(Option<u64>) -> Result<SqlVal, String> + Send + Sync>;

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

unsafe extern "C" fn agg_step_trampoline(ctx: *mut c_void, argc: c_int, argv: *mut *mut c_void) {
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
