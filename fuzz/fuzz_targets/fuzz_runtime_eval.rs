#![no_main]

use libfuzzer_sys::fuzz_target;
use pyc_rt::heap::with_rt;
use pyc_rt::ops;
use pyc_rt::val::PyVal;

fuzz_target!(|data: &[u8]| {
    if data.len() > 16 * 1024 {
        return;
    }
    pyc_stdlib::register_stdlib();
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let s_val = with_rt(|rt| rt.alloc_str(text.to_owned()));
    // Exercise JSON decoder and regex compiler safely on arbitrary untrusted input.
    let json_mod = ops::py_import("json");
    let loads = ops::py_getattr(json_mod, "loads");
    let _ = ops::call_value(loads, &[s_val], &[]);
    ops::clear_exc();

    let re_mod = ops::py_import("re");
    let compile = ops::py_getattr(re_mod, "compile");
    let _ = ops::call_value(compile, &[s_val], &[]);
    ops::clear_exc();

    let _ = PyVal::NONE;
});
