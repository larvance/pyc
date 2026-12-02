//! Clean-room native extension dynamic loader and buffer hook.

#[allow(unused_imports)]
use super::*;

// =========================================================================
// Part 3: Clean-Room Native Extension Importer (Tried BEFORE Tier-1 Bridge)
// =========================================================================

pub(super) fn collect_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let live = with_rt_mut(|rt| {
        let pid = rt
            .modules
            .get("sys")
            .copied()
            .and_then(PyVal::as_obj)
            .and_then(|sid| {
                (pyc_rt::arena::with_obj(sid, |__o| match __o {
                    PycObj::Module { attrs, .. } => attrs.get("path"),
                    _ => None,
                }))
                .flatten()
            })
            .and_then(PyVal::as_obj);
        if let Some(pid) = pid
            && let Some(xs) = rt.list_to_vals(pid)
        {
            return xs
                .iter()
                .filter_map(|&v| {
                    v.as_obj().and_then(|id| {
                        (pyc_rt::arena::with_obj(id, |__o| match __o {
                            PycObj::Str(s) => Some(s.to_owned_string()),
                            _ => None,
                        }))
                        .flatten()
                    })
                })
                .collect();
        }
        rt.sys_path.clone()
    });
    for p in live {
        if !p.is_empty() {
            dirs.push(PathBuf::from(p));
        }
    }
    let isolated = with_rt(|rt| rt.isolated);
    if !isolated {
        if let Ok(env_pp) = std::env::var("PYTHONPATH") {
            for p in env_pp.split(':') {
                if !p.is_empty() {
                    let pb = PathBuf::from(p);
                    if !dirs.contains(&pb) {
                        dirs.push(pb);
                    }
                }
            }
        }
        dirs.push(PathBuf::from("."));
    }
    if let Some(ext_dir) = pyc_rt::heap::materialize_bundled_ext_dir()
        && !dirs.contains(&ext_dir)
    {
        dirs.insert(0, ext_dir);
    }
    dirs
}

pub(super) fn native_capi_import_hook(mod_name: &str) -> Option<PyVal> {
    let leaf = mod_name.rsplit('.').next().unwrap_or(mod_name);
    let rel_dir = mod_name.replace('.', "/");
    let suffixes = [
        ".pyc_capi.so",
        ".hpy.so",
        ".abi3.so",
        ".so",
        ".cpython-314-x86_64-linux-gnu.so",
    ];

    let dirs = collect_search_dirs();
    for dir in dirs {
        for suf in suffixes {
            let cand = dir.join(format!("{rel_dir}{suf}"));
            if !cand.is_file() {
                continue;
            }
            let Ok(cpath) = CString::new(cand.to_string_lossy().as_bytes()) else {
                continue;
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if handle.is_null() {
                continue;
            }

            // 1. Check for Native HPy entry point (`HPyInit_<leaf>`)
            if let Ok(hsym) = CString::new(format!("HPyInit_{leaf}")) {
                let hinit = unsafe { dlsym(handle, hsym.as_ptr()) };
                if !hinit.is_null() {
                    let init_fn: unsafe extern "C" fn(*mut HPyContext) -> HPy =
                        unsafe { std::mem::transmute(hinit) };
                    let m = unsafe { init_fn(get_hpy_ctx()) };
                    if m.i != 0 {
                        return Some(m.to_val());
                    }
                    return None;
                }
            }

            // 2. Check for Clean-Room `abi3` / Core C-API marker (`pyc_capi_native_abi_version`) + `PyInit_<leaf>`
            let marker = unsafe { dlsym(handle, c"pyc_capi_native_abi_version".as_ptr()) };
            if !marker.is_null()
                && let Ok(psym) = CString::new(format!("PyInit_{leaf}"))
            {
                let pinit = unsafe { dlsym(handle, psym.as_ptr()) };
                if !pinit.is_null() {
                    let init_fn: unsafe extern "C" fn() -> *mut PycPyObject =
                        unsafe { std::mem::transmute(pinit) };
                    let m = with_capi_frame(|| unsafe { init_fn() });
                    if !m.is_null() {
                        // Phase 36: PEP 489 multi-phase module initialization (`PyModuleDef_Init`)
                        if let Some(mp_mod) = abi3_ext::try_exec_multiphase_marker(m) {
                            return Some(mp_mod);
                        }
                        return Some(unsafe { ptr_to_pyval_owned(m) });
                    }
                    return None;
                }
            }

            // Not a Phase 11 clean-room native module -> close handle and let Phase 10 bridge handle it!
            unsafe { dlclose(handle) };
        }
    }
    None
}
