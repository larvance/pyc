//! Phase 19 Grand Verification Suite — Drop-In Python CLI, PEP 405 `venv`/`pyvenv.cfg` Discovery,
//! DWARF v4 `.debug_line`/`.debug_info` Emission (`-g`), and Standalone Static Bundler (`pyc bundle`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase19_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("mkdir {}: {e}", dir.display()));
    dir
}

fn pyc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pyc-cli")
}

fn run_cmd(
    bin: &str,
    args: &[&str],
    cwd: &Path,
    envs: &[(&str, &str)],
    remove_envs: &[&str],
) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args).current_dir(cwd);
    for k in remove_envs {
        cmd.env_remove(k);
    }
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output()
        .unwrap_or_else(|e| panic!("failed to run {bin} {args:?}: {e}"))
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn phase19_dropin_cli_flags_c_m_o_u_i_v_and_pythonpath() {
    let root = fresh_dir("cli");

    // 1. `-V` / `--version`
    let ver = run_cmd(pyc_bin(), &["-V"], &root, &[], &[]);
    assert!(ver.status.success(), "pyc -V failed: {}", stderr_str(&ver));
    let ver_out = stdout_str(&ver);
    assert!(
        ver_out.starts_with("Python 3.14."),
        "unexpected -V output: {ver_out:?}"
    );

    // 2. `-c <code> [args...]` with exact `sys.argv` parity against CPython 3.14
    let code = "import sys; print(sys.argv, sum(range(101)), '__file__' in globals())";
    let cpy_c = run_cmd(
        "/usr/bin/python3.14",
        &["-c", code, "alpha", "42"],
        &root,
        &[],
        &["PYTHONPATH", "VIRTUAL_ENV"],
    );
    let pyc_c = run_cmd(
        pyc_bin(),
        &["-c", code, "alpha", "42"],
        &root,
        &[],
        &["PYTHONPATH", "VIRTUAL_ENV"],
    );
    assert!(
        pyc_c.status.success(),
        "pyc -c failed:\nstdout: {}\nstderr: {}",
        stdout_str(&pyc_c),
        stderr_str(&pyc_c)
    );
    assert_eq!(stdout_str(&pyc_c), stdout_str(&cpy_c), "-c output mismatch");

    // 3. `-m <module>` for both a flat module and a package (`__main__.py` + relative import)
    fs::write(
        root.join("solo_mod.py"),
        "import sys\nprint('solo', __name__, __package__, sys.argv[1:])\n",
    )
    .unwrap_or_else(|e| panic!("write solo_mod: {e}"));
    let pkg_dir = root.join("mypkg");
    fs::create_dir_all(&pkg_dir).unwrap_or_else(|e| panic!("mkdir mypkg: {e}"));
    fs::write(pkg_dir.join("__init__.py"), "PKG_TAG = 'mypkg-init'\n")
        .unwrap_or_else(|e| panic!("write __init__: {e}"));
    fs::write(pkg_dir.join("util.py"), "def mul7(x):\n    return x * 7\n")
        .unwrap_or_else(|e| panic!("write util: {e}"));
    fs::write(
        pkg_dir.join("__main__.py"),
        "import sys\nfrom .util import mul7\nfrom . import PKG_TAG\nprint('pkg', __name__, __package__, PKG_TAG, mul7(6), sys.argv[1:])\n",
    )
    .unwrap_or_else(|e| panic!("write __main__: {e}"));

    for args in [&["-m", "solo_mod", "x", "y"][..], &["-m", "mypkg", "z"][..]] {
        let cpy_m = run_cmd(
            "/usr/bin/python3.14",
            args,
            &root,
            &[],
            &["PYTHONPATH", "VIRTUAL_ENV"],
        );
        let pyc_m = run_cmd(pyc_bin(), args, &root, &[], &["PYTHONPATH", "VIRTUAL_ENV"]);
        assert!(
            pyc_m.status.success(),
            "pyc {args:?} failed:\nstdout: {}\nstderr: {}",
            stdout_str(&pyc_m),
            stderr_str(&pyc_m)
        );
        assert_eq!(stdout_str(&pyc_m), stdout_str(&cpy_m), "{args:?} mismatch");
    }

    // 4. `-O` / `-OO`: `assert` stripping, `__debug__`, `sys.flags.optimize`, and docstring stripping
    let opt_py = root.join("opt_check.py");
    fs::write(
        &opt_py,
        r#"import sys
def documented():
    "doc text"
    return 1

def check():
    hit = 0
    try:
        assert False, "boom"
    except AssertionError:
        hit = 1
    print(__debug__, sys.flags.optimize, hit, documented.__doc__)

check()
"#,
    )
    .unwrap_or_else(|e| panic!("write opt_check: {e}"));

    for flag in [None, Some("-O"), Some("-OO")] {
        let opt_s = opt_py.to_string_lossy().into_owned();
        let argv: Vec<&str> = match flag {
            Some(f) => vec![f, &opt_s],
            None => vec![&opt_s],
        };
        let cpy_o = run_cmd(
            "/usr/bin/python3.14",
            &argv,
            &root,
            &[],
            &["PYTHONPATH", "VIRTUAL_ENV"],
        );
        let pyc_o = run_cmd(pyc_bin(), &argv, &root, &[], &["PYTHONPATH", "VIRTUAL_ENV"]);
        assert!(
            pyc_o.status.success(),
            "pyc {argv:?} failed:\n{}",
            stderr_str(&pyc_o)
        );
        assert_eq!(
            stdout_str(&pyc_o),
            stdout_str(&cpy_o),
            "flag {flag:?} mismatch"
        );
    }

    // 5. `-u` (unbuffered stdout/stderr + `print(..., file=sys.stderr, flush=True)`)
    let u_code = "import sys; print('out1'); sys.stdout.write('out2\\n'); print('err1', file=sys.stderr, flush=True)";
    let cpy_u = run_cmd(
        "/usr/bin/python3.14",
        &["-u", "-c", u_code],
        &root,
        &[],
        &[],
    );
    let pyc_u = run_cmd(pyc_bin(), &["-u", "-c", u_code], &root, &[], &[]);
    assert!(
        pyc_u.status.success(),
        "pyc -u failed: {}",
        stderr_str(&pyc_u)
    );
    assert_eq!(stdout_str(&pyc_u), stdout_str(&cpy_u), "-u stdout mismatch");
    assert_eq!(stderr_str(&pyc_u), stderr_str(&cpy_u), "-u stderr mismatch");

    // 6. `PYTHONPATH` vs `-I` (isolated mode)
    let extra = root.join("extra_lib");
    fs::create_dir_all(&extra).unwrap_or_else(|e| panic!("mkdir extra: {e}"));
    fs::write(extra.join("ext_helper.py"), "VAL = 999\n")
        .unwrap_or_else(|e| panic!("write ext_helper: {e}"));
    let extra_s = extra.to_string_lossy().into_owned();

    let pp_code = "import sys, ext_helper; print(ext_helper.VAL, sys.flags.isolated)";
    let cpy_pp = run_cmd(
        "/usr/bin/python3.14",
        &["-c", pp_code],
        &root,
        &[("PYTHONPATH", &extra_s)],
        &["VIRTUAL_ENV"],
    );
    let pyc_pp = run_cmd(
        pyc_bin(),
        &["-c", pp_code],
        &root,
        &[("PYTHONPATH", &extra_s)],
        &["VIRTUAL_ENV"],
    );
    assert!(
        pyc_pp.status.success(),
        "PYTHONPATH failed: {}",
        stderr_str(&pyc_pp)
    );
    assert_eq!(
        stdout_str(&pyc_pp),
        stdout_str(&cpy_pp),
        "PYTHONPATH mismatch"
    );

    // Under `-I`, `PYTHONPATH` MUST be ignored and `sys.flags.isolated == 1` and `""` absent from `sys.path`.
    let iso_code = "import sys\nfound = True\ntry:\n    import ext_helper\nexcept ModuleNotFoundError:\n    found = False\nprint(sys.flags.isolated, '' in sys.path, found)\n";
    let cpy_i = run_cmd(
        "/usr/bin/python3.14",
        &["-I", "-c", iso_code],
        &root,
        &[("PYTHONPATH", &extra_s)],
        &["VIRTUAL_ENV"],
    );
    let pyc_i = run_cmd(
        pyc_bin(),
        &["-I", "-c", iso_code],
        &root,
        &[("PYTHONPATH", &extra_s)],
        &["VIRTUAL_ENV"],
    );
    assert!(
        pyc_i.status.success(),
        "pyc -I failed: {}",
        stderr_str(&pyc_i)
    );
    assert_eq!(
        stdout_str(&pyc_i),
        stdout_str(&cpy_i),
        "-I isolated mismatch"
    );

    // 7. `sys.exit(code)` returns exact exit status with zero spurious traceback.
    let ex42 = run_cmd(
        pyc_bin(),
        &["-c", "import sys; sys.exit(42)"],
        &root,
        &[],
        &[],
    );
    assert_eq!(ex42.status.code(), Some(42), "sys.exit(42) code mismatch");
    assert!(
        stderr_str(&ex42).is_empty(),
        "unexpected stderr on sys.exit(42): {}",
        stderr_str(&ex42)
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn phase19_pep405_venv_pyvenv_cfg_site_packages_and_pth_discovery() {
    let root = fresh_dir("venv");
    let venv = root.join("myvenv");
    let site_pkg = venv.join("lib").join("python3.14").join("site-packages");
    let editable_src = root.join("editable_repo");
    fs::create_dir_all(site_pkg.join("vpkg")).unwrap_or_else(|e| panic!("mkdir vpkg: {e}"));
    fs::create_dir_all(editable_src.join("editmod"))
        .unwrap_or_else(|e| panic!("mkdir editmod: {e}"));

    fs::write(
        venv.join("pyvenv.cfg"),
        "home = /usr/bin\ninclude-system-site-packages = false\nversion = 3.14.0\n",
    )
    .unwrap_or_else(|e| panic!("write pyvenv.cfg: {e}"));
    fs::write(
        site_pkg.join("vpkg").join("__init__.py"),
        "def double(n):\n    return n * 2\n",
    )
    .unwrap_or_else(|e| panic!("write vpkg: {e}"));
    fs::write(
        site_pkg.join("editable.pth"),
        format!("# editable install\n{}\n", editable_src.display()),
    )
    .unwrap_or_else(|e| panic!("write .pth: {e}"));
    fs::write(
        editable_src.join("editmod").join("__init__.py"),
        "TAG = 'editable-ok'\n",
    )
    .unwrap_or_else(|e| panic!("write editmod: {e}"));

    let app_py = root.join("use_venv.py");
    fs::write(
        &app_py,
        "import sys, vpkg, editmod\nprint(vpkg.double(21), editmod.TAG, 'myvenv' in sys.prefix)\n",
    )
    .unwrap_or_else(|e| panic!("write app: {e}"));
    let app_s = app_py.to_string_lossy().into_owned();
    let venv_s = venv.to_string_lossy().into_owned();

    // 1. Discovery via `VIRTUAL_ENV` environment variable.
    let out_env = run_cmd(
        pyc_bin(),
        &[&app_s],
        &root,
        &[("VIRTUAL_ENV", &venv_s)],
        &["PYTHONPATH", "PYC_VENV"],
    );
    assert!(
        out_env.status.success(),
        "VIRTUAL_ENV run failed:\nstdout: {}\nstderr: {}",
        stdout_str(&out_env),
        stderr_str(&out_env)
    );
    assert_eq!(stdout_str(&out_env), "42 editable-ok True\n");

    // 2. Discovery via explicit `--venv <dir>` flag (without VIRTUAL_ENV).
    let out_flag = run_cmd(
        pyc_bin(),
        &["--venv", &venv_s, &app_s],
        &root,
        &[],
        &["PYTHONPATH", "VIRTUAL_ENV", "PYC_VENV"],
    );
    assert!(
        out_flag.status.success(),
        "--venv run failed:\n{}",
        stderr_str(&out_flag)
    );
    assert_eq!(stdout_str(&out_flag), "42 editable-ok True\n");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn phase19_dwarf_debug_line_tables_cranelift_and_llvm() {
    let root = fresh_dir("dwarf");
    let sub_py = root.join("sub_math.py");
    let main_py = root.join("dwarf_app.py");
    fs::write(
        &sub_py,
        "\
# line 1 comment
def triple_plus(x):
    y = x * 3
    return y + 1
",
    )
    .unwrap_or_else(|e| panic!("write sub_math: {e}"));
    fs::write(
        &main_py,
        "\
import sub_math

def compute_sum(n):
    total = 0
    for i in range(n):
        total += sub_math.triple_plus(i)
    return total

def helper(a, b):
    c = a * a + b * b
    return c

res = compute_sum(10)
h = helper(3, 4)
print(res, h)
",
    )
    .unwrap_or_else(|e| panic!("write dwarf_app: {e}"));

    let main_s = main_py.to_string_lossy().into_owned();
    let cpy = run_cmd(
        "/usr/bin/python3.14",
        &[&main_s],
        &root,
        &[],
        &["PYTHONPATH"],
    );
    assert!(cpy.status.success(), "CPython failed: {}", stderr_str(&cpy));
    let expected = stdout_str(&cpy);
    assert_eq!(expected, "145 25\n");

    for backend in ["cranelift", "llvm"] {
        let exe = root.join(format!("dwarf_bin_{backend}"));
        let exe_s = exe.to_string_lossy().into_owned();
        let build = run_cmd(
            pyc_bin(),
            &["build", "-g", "--backend", backend, "-o", &exe_s, &main_s],
            &root,
            &[],
            &[],
        );
        assert!(
            build.status.success(),
            "pyc build -g --backend {backend} failed:\n{}",
            stderr_str(&build)
        );

        let run = run_cmd(&exe_s, &[], &root, &[], &[]);
        assert!(run.status.success(), "dwarf binary ({backend}) failed");
        assert_eq!(stdout_str(&run), expected, "{backend} output mismatch");

        let sec = run_cmd("readelf", &["-S", "-W", &exe_s], &root, &[], &[]);
        assert!(sec.status.success(), "readelf -S failed");
        let sec_out = stdout_str(&sec);
        assert!(
            sec_out.contains(".debug_line") && sec_out.contains(".debug_info"),
            "{backend}: missing DWARF sections in readelf -S:\n{sec_out}"
        );

        let dl = run_cmd(
            "readelf",
            &["--debug-dump=decodedline", &exe_s],
            &root,
            &[],
            &[],
        );
        assert!(
            dl.status.success(),
            "readelf --debug-dump=decodedline failed"
        );
        let dl_out = stdout_str(&dl);
        assert!(
            dl_out.contains("dwarf_app.py"),
            "{backend}: decodedline missing dwarf_app.py:\n{dl_out}"
        );
        assert!(
            dl_out.contains("sub_math.py"),
            "{backend}: decodedline missing sub_math.py:\n{dl_out}"
        );
        // Verify concrete Python source line numbers from `dwarf_app.py` were decoded.
        let has_main_lines = [" 4 ", " 5 ", " 6 ", " 10 ", " 13 ", " 15 "]
            .iter()
            .filter(|needle| dl_out.contains(*needle))
            .count();
        assert!(
            has_main_lines >= 3,
            "{backend}: expected >= 3 decoded Python line entries, got {has_main_lines}:\n{dl_out}"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn phase19_standalone_bundle_zero_runtime_so_and_embedded_assets() {
    let root = fresh_dir("bundle");
    let proj = root.join("proj");
    let venv = root.join("venv");
    let site_pkg = venv.join("lib").join("python3.14").join("site-packages");
    let templates = proj.join("templates");
    let deploy_dir = root.join("isolated_deploy");

    fs::create_dir_all(proj.join("pkg")).unwrap_or_else(|e| panic!("mkdir pkg: {e}"));
    fs::create_dir_all(&templates).unwrap_or_else(|e| panic!("mkdir templates: {e}"));
    fs::create_dir_all(site_pkg.join("vgreeter")).unwrap_or_else(|e| panic!("mkdir vgreeter: {e}"));
    fs::create_dir_all(&deploy_dir).unwrap_or_else(|e| panic!("mkdir deploy: {e}"));

    fs::write(
        venv.join("pyvenv.cfg"),
        "home = /usr/bin\ninclude-system-site-packages = false\n",
    )
    .unwrap_or_else(|e| panic!("write pyvenv.cfg: {e}"));
    fs::write(
        site_pkg.join("vgreeter").join("__init__.py"),
        "def greet(who):\n    return f'hi {who}'\n",
    )
    .unwrap_or_else(|e| panic!("write vgreeter: {e}"));

    fs::write(proj.join("pkg").join("__init__.py"), "SCALE = 10\n")
        .unwrap_or_else(|e| panic!("write pkg init: {e}"));
    fs::write(
        proj.join("pkg").join("calc.py"),
        "from . import SCALE\ndef score(n):\n    return n * SCALE + 5\n",
    )
    .unwrap_or_else(|e| panic!("write calc: {e}"));

    fs::write(
        proj.join("config.json"),
        "{\"mode\":\"standalone\",\"k\":7}",
    )
    .unwrap_or_else(|e| panic!("write config.json: {e}"));
    fs::write(templates.join("banner.txt"), "PYC-BUNDLE-OK")
        .unwrap_or_else(|e| panic!("write banner.txt: {e}"));

    let app_py = proj.join("app.py");
    fs::write(
        &app_py,
        r#"import sys, json, colorsys
import pkg.calc as calc
import vgreeter
import pyc_bundle

cfg = json.loads(pyc_bundle.read_text("config.json"))
banner = pyc_bundle.read_bytes("templates/banner.txt").decode("utf-8")
hsv = colorsys.rgb_to_hsv(1.0, 0.5, 0.0)
print(
    getattr(sys, "frozen", False),
    calc.score(cfg["k"]),
    vgreeter.greet(cfg["mode"]),
    banner,
    round(hsv[0], 4),
    pyc_bundle.list_assets(),
)
"#,
    )
    .unwrap_or_else(|e| panic!("write app.py: {e}"));

    let bundled_exe = deploy_dir.join("app_standalone");
    let app_s = app_py.to_string_lossy().into_owned();
    let exe_s = bundled_exe.to_string_lossy().into_owned();
    let venv_s = venv.to_string_lossy().into_owned();
    let cfg_s = format!("{}:config.json", proj.join("config.json").display());
    let tpl_s = format!("{}:templates", templates.display());

    let bundle = run_cmd(
        pyc_bin(),
        &[
            "bundle", &app_s, "-o", &exe_s, "--venv", &venv_s, "--asset", &cfg_s, "--asset", &tpl_s,
        ],
        &proj,
        &[],
        &["PYTHONPATH", "VIRTUAL_ENV"],
    );
    assert!(
        bundle.status.success(),
        "pyc bundle failed:\nstdout: {}\nstderr: {}",
        stdout_str(&bundle),
        stderr_str(&bundle)
    );

    // 1. Verify ZERO dependency on `libpyc_runtime.so` and `libpython` via `ldd`.
    let ldd = run_cmd("ldd", &[&exe_s], &deploy_dir, &[], &[]);
    assert!(ldd.status.success(), "ldd failed: {}", stderr_str(&ldd));
    let ldd_out = stdout_str(&ldd);
    assert!(
        !ldd_out.contains("libpyc_runtime"),
        "bundled binary must NOT depend on libpyc_runtime.so:\n{ldd_out}"
    );
    assert!(
        !ldd_out.contains("libpython"),
        "bundled binary must NOT depend on libpython:\n{ldd_out}"
    );
    assert!(
        !ldd_out.contains("not found"),
        "bundled binary has unresolved shared libs:\n{ldd_out}"
    );

    // 2. Delete ALL source files, venv, and assets before running the standalone executable!
    fs::remove_dir_all(&proj).unwrap_or_else(|e| panic!("rm proj: {e}"));
    fs::remove_dir_all(&venv).unwrap_or_else(|e| panic!("rm venv: {e}"));

    let run = run_cmd(
        &exe_s,
        &[],
        &deploy_dir,
        &[],
        &["PYTHONPATH", "VIRTUAL_ENV", "PYC_VENV"],
    );
    assert!(
        run.status.success(),
        "standalone bundled binary failed after deleting all sources:\nstdout: {}\nstderr: {}",
        stdout_str(&run),
        stderr_str(&run)
    );
    assert_eq!(
        stdout_str(&run),
        "True 75 hi standalone PYC-BUNDLE-OK 0.0833 ['config.json', 'templates/banner.txt']\n"
    );

    let _ = fs::remove_dir_all(&root);
}
