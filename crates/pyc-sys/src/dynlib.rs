//! Portable dynamic library loader (`dlopen`/`dlsym`/`dlclose` on Unix,
//! `LoadLibraryW`/`GetProcAddress`/`FreeLibrary` on Windows).
//!
//! All `unsafe` OS dynamic-loader syscalls are strictly isolated to this single module.

#![allow(unsafe_code)]

use std::ffi::{CString, c_void};

#[cfg(unix)]
mod imp {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};

    const RTLD_NOW: c_int = 2;
    const RTLD_LOCAL: c_int = 0;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub(super) fn last_error() -> String {
        // SAFETY: `dlerror` returns NULL or a valid static/thread-local C string.
        let p = unsafe { dlerror() };
        if p.is_null() {
            "unknown dynamic loader error".to_owned()
        } else {
            // SAFETY: non-null pointer returned by `dlerror` is NUL-terminated.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    pub(super) fn open(name: &CString) -> Result<*mut c_void, String> {
        // SAFETY: `name` is a valid NUL-terminated C string.
        let h = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if h.is_null() {
            Err(last_error())
        } else {
            Ok(h)
        }
    }

    pub(super) fn symbol(handle: *mut c_void, sym: &CString) -> Option<*mut c_void> {
        // SAFETY: `handle` is a live `dlopen` handle and `sym` is a valid C string.
        let p = unsafe { dlsym(handle, sym.as_ptr()) };
        if p.is_null() { None } else { Some(p) }
    }

    pub(super) fn close(handle: *mut c_void) {
        if !handle.is_null() {
            // SAFETY: `handle` was returned by `dlopen` and is closed once on Drop.
            let _ = unsafe { dlclose(handle) };
        }
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::{CString, c_char, c_void};

    unsafe extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub(super) fn open(name: &CString) -> Result<*mut c_void, String> {
        let s = name.to_string_lossy();
        let wide: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 string.
        let h = unsafe { LoadLibraryW(wide.as_ptr()) };
        if h.is_null() {
            let code = unsafe { GetLastError() };
            Err(format!("LoadLibraryW failed with Win32 error {code}"))
        } else {
            Ok(h)
        }
    }

    pub(super) fn symbol(handle: *mut c_void, sym: &CString) -> Option<*mut c_void> {
        // SAFETY: `handle` is a live `HMODULE` and `sym` is a valid NUL-terminated ASCII string.
        let p = unsafe { GetProcAddress(handle, sym.as_ptr()) };
        if p.is_null() { None } else { Some(p) }
    }

    pub(super) fn close(handle: *mut c_void) {
        if !handle.is_null() {
            // SAFETY: `handle` was returned by `LoadLibraryW` and is freed once on Drop.
            let _ = unsafe { FreeLibrary(handle) };
        }
    }
}

/// RAII handle to a dynamically loaded shared library (`.so`, `.dylib`, or `.dll`).
#[derive(Debug)]
pub struct DynamicLib {
    handle: *mut c_void,
    name: String,
}

// SAFETY: OS shared-library handles (`dlopen`/`HMODULE`) are process-global immutable handles.
unsafe impl Send for DynamicLib {}
unsafe impl Sync for DynamicLib {}

impl DynamicLib {
    /// Opens a shared library by filename or absolute path.
    pub fn open(name: &str) -> Result<Self, String> {
        let cname = CString::new(name)
            .map_err(|_| format!("library path contains interior NUL byte: {name:?}"))?;
        let handle = imp::open(&cname).map_err(|e| format!("cannot load '{name}': {e}"))?;
        Ok(Self {
            handle,
            name: name.to_owned(),
        })
    }

    /// Tries opening each candidate in order, returning the first library that loads.
    pub fn open_any(candidates: &[String]) -> Result<Self, String> {
        let mut last_err = "no candidate libraries provided".to_owned();
        for cand in candidates {
            match Self::open(cand) {
                Ok(lib) => return Ok(lib),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    /// Returns the name or path used to open this library.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Looks up an exported symbol address (`None` if not present).
    pub fn symbol_raw(&self, sym: &str) -> Option<*mut c_void> {
        let csym = CString::new(sym).ok()?;
        imp::symbol(self.handle, &csym)
    }
}

impl Drop for DynamicLib {
    fn drop(&mut self) {
        imp::close(self.handle);
        self.handle = std::ptr::null_mut();
    }
}
