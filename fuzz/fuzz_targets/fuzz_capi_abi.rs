#![no_main]

use std::ffi::CString;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 1024 {
        return;
    }
    // Feed arbitrary NUL-free format strings through clean-room C-API string & int builders.
    let clean: Vec<u8> = data.iter().copied().filter(|&b| b != 0).collect();
    let Ok(cstr) = CString::new(clean) else {
        return;
    };
    let ptr = pyc_capi::pyc_PyUnicode_FromString(cstr.as_ptr());
    if !ptr.is_null() {
        let _ = pyc_capi::pyc_PyUnicode_AsUTF8(ptr);
        pyc_capi::pyc_Py_DecRef(ptr);
    }
    pyc_capi::pyc_PyErr_Clear();
});
