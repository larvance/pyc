//! Phase 45 Grand Verification Test:
//! Production DX — GDB/LLDB `PyVal` Pretty-Printers, `pyc-lsp` Language Server,
//! Bit-for-Bit Deterministic Reproducible Builds (SHA-256), `pyc profile` Flamegraph/Perf-Map,
//! and Multi-OS CI / 1.0 Release Workflows.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;

use pyc_lsp::{read_lsp_message, run_stdio_loop, write_lsp_message};
use pyc_rt::val::{INLINE_INT_MAX, INLINE_INT_MIN, ObjId, PyVal};

fn make_temp_dir(label: &str) -> Result<PathBuf, String> {
    let dir = std::env::temp_dir().join(format!(
        "pyc_grand45_{label}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create temp dir {}: {e}", dir.display()))?;
    Ok(dir)
}

fn ws_root() -> Result<PathBuf, String> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| "could not resolve workspace root".to_owned())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let out = Command::new("/usr/bin/sha256sum")
        .arg(path)
        .output()
        .map_err(|e| format!("failed to run sha256sum: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "sha256sum failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.split_whitespace()
        .next()
        .map(str::to_owned)
        .ok_or_else(|| "empty sha256sum output".to_owned())
}

#[test]
fn phase45_gdb_lldb_pyval_pretty_printers_and_live_gdb() -> Result<(), String> {
    let root = ws_root()?;
    let gdb_script = root.join("tools/gdb/pyc_printers.py");
    let lldb_script = root.join("tools/lldb/pyc_formatters.py");
    assert!(gdb_script.is_file(), "missing tools/gdb/pyc_printers.py");
    assert!(
        lldb_script.is_file(),
        "missing tools/lldb/pyc_formatters.py"
    );

    // Emit exact real NaN-boxed bit patterns from `pyc_rt::val::PyVal`.
    let int_42 = PyVal::try_from_inline_int(42).ok_or_else(|| "42 should fit inline".to_owned())?;
    let int_neg =
        PyVal::try_from_inline_int(-1337).ok_or_else(|| "-1337 should fit inline".to_owned())?;
    let int_min = PyVal::try_from_inline_int(INLINE_INT_MIN)
        .ok_or_else(|| "INLINE_INT_MIN should fit inline".to_owned())?;
    let int_max = PyVal::try_from_inline_int(INLINE_INT_MAX)
        .ok_or_else(|| "INLINE_INT_MAX should fit inline".to_owned())?;
    let obj_val = PyVal::from_obj(ObjId::from_parts(7, 12_345));

    let vectors: Vec<(u64, String)> = vec![
        (PyVal::NONE.to_bits(), "PyNone".to_owned()),
        (PyVal::FALSE.to_bits(), "PyBool(False)".to_owned()),
        (PyVal::TRUE.to_bits(), "PyBool(True)".to_owned()),
        (
            PyVal::STOP_ITER.to_bits(),
            "PySentinel(StopIteration)".to_owned(),
        ),
        (int_42.to_bits(), "PyInt(42)".to_owned()),
        (int_neg.to_bits(), "PyInt(-1337)".to_owned()),
        (int_min.to_bits(), format!("PyInt({INLINE_INT_MIN})")),
        (int_max.to_bits(), format!("PyInt({INLINE_INT_MAX})")),
        (
            PyVal::from_float(3.25).to_bits(),
            "PyFloat(3.25)".to_owned(),
        ),
        (
            PyVal::from_float(f64::NAN).to_bits(),
            "PyFloat(nan)".to_owned(),
        ),
        (
            obj_val.to_bits(),
            format!(
                "PyObj(shard=7, slot=12345, id=0x{:08x})",
                ObjId::from_parts(7, 12_345).0
            ),
        ),
    ];

    let mut py_check = String::from(
        r#"import importlib.util, sys
def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
gdb_m = load_mod('pyc_printers', sys.argv[1])
lldb_m = load_mod('pyc_formatters', sys.argv[2])
cases = [
"#,
    );
    for (bits, expected) in &vectors {
        py_check.push_str(&format!("    (0x{bits:016x}, {expected:?}),\n"));
    }
    py_check.push_str(
        r#"]
for bits, exp in cases:
    g = gdb_m.decode_pyval(bits)
    l = lldb_m.decode_pyval(bits)
    assert g == exp, f'GDB mismatch for {hex(bits)}: {g!r} != {exp!r}'
    assert l == exp, f'LLDB mismatch for {hex(bits)}: {l!r} != {exp!r}'
print('DECODED_OK', len(cases))
"#,
    );

    let out = Command::new("/usr/bin/python3.14")
        .arg("-B")
        .arg("-c")
        .arg(&py_check)
        .arg(&gdb_script)
        .arg(&lldb_script)
        .output()
        .map_err(|e| format!("failed running python3.14 decoder check: {e}"))?;
    assert!(
        out.status.success(),
        "GDB/LLDB decoder parity check failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        format!("DECODED_OK {}", vectors.len())
    );

    // Live `/usr/bin/gdb -batch` verification when GDB is installed on host.
    if Path::new("/usr/bin/gdb").is_file() {
        let gdb_out = Command::new("/usr/bin/gdb")
            .arg("-batch")
            .arg("-nx")
            .arg("-ex")
            .arg(format!("source {}", gdb_script.display()))
            .arg("-ex")
            .arg(format!(
                "pyc-val (unsigned long long)0x{:016x}",
                int_neg.to_bits()
            ))
            .arg("-ex")
            .arg(format!(
                "pyc-val (unsigned long long)0x{:016x}",
                obj_val.to_bits()
            ))
            .output()
            .map_err(|e| format!("failed invoking /usr/bin/gdb: {e}"))?;
        assert!(
            gdb_out.status.success(),
            "gdb -batch failed:\n{}",
            String::from_utf8_lossy(&gdb_out.stderr)
        );
        let stdout = String::from_utf8_lossy(&gdb_out.stdout);
        assert!(
            stdout.contains("PyInt(-1337)"),
            "expected PyInt(-1337) from live gdb:\n{stdout}"
        );
        assert!(
            stdout.contains("PyObj(shard=7, slot=12345"),
            "expected PyObj(...) from live gdb:\n{stdout}"
        );
        eprintln!("[phase45] live /usr/bin/gdb pretty-printer & pyc-val command PASSED");
    }

    Ok(())
}

#[test]
fn phase45_pyc_lsp_stdio_protocol_roundtrip() -> Result<(), String> {
    let mut input_wire: Vec<u8> = Vec::new();
    let messages = [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"processId":null,"rootUri":null,"capabilities":{}}}"#,
        r#"{"jsonrpc":"2.0","method":"initialized","params":{}}"#,
        r#"{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///demo.py","languageId":"python","version":1,"text":"def broken(:\n    pass\n"}}}"#,
        r#"{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///demo.py","version":2},"contentChanges":[{"text":"def fib(n: int) -> int:\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nclass Point:\n    def __init__(self, x, y):\n        self.x = x\n        self.y = y\n\nprint(fib(10))\n"}]}}"#,
        r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///demo.py"},"position":{"line":0,"character":4}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"method":"textDocument/inlayHint","params":{"textDocument":{"uri":"file:///demo.py"},"range":{"start":{"line":0,"character":0},"end":{"line":10,"character":0}}}}"#,
        r#"{"jsonrpc":"2.0","id":4,"method":"textDocument/documentSymbol","params":{"textDocument":{"uri":"file:///demo.py"}}}"#,
        r#"{"jsonrpc":"2.0","id":5,"method":"shutdown","params":null}"#,
        r#"{"jsonrpc":"2.0","method":"exit","params":null}"#,
    ];

    for m in messages {
        write_lsp_message(&mut input_wire, m)?;
    }

    let mut reader = Cursor::new(input_wire);
    let mut output_wire: Vec<u8> = Vec::new();
    run_stdio_loop(&mut reader, &mut output_wire)?;

    let mut out_reader = Cursor::new(output_wire);
    let mut responses = Vec::new();
    while let Some(msg) = read_lsp_message(&mut out_reader)? {
        responses.push(msg);
    }

    // Expected 7 outbound messages:
    // 0: initialize response
    // 1: publishDiagnostics (syntax error)
    // 2: publishDiagnostics (clean after didChange)
    // 3: hover response
    // 4: inlayHint response
    // 5: documentSymbol response
    // 6: shutdown response
    assert_eq!(
        responses.len(),
        7,
        "expected 7 LSP outbound messages, got {}: {responses:#?}",
        responses.len()
    );
    assert!(responses[0].contains("\"hoverProvider\":true"));
    assert!(responses[0].contains("\"inlayHintProvider\":true"));
    assert!(responses[0].contains("\"pyc-lsp\""));

    assert!(
        responses[1].contains("textDocument/publishDiagnostics")
            && !responses[1].contains("\"diagnostics\":[]"),
        "expected syntax error diagnostic in message 1: {}",
        responses[1]
    );
    assert!(
        responses[2].contains("textDocument/publishDiagnostics")
            && responses[2].contains("\"diagnostics\":[]"),
        "expected clean diagnostics after didChange: {}",
        responses[2]
    );
    assert!(
        responses[3].contains("def fib(") && responses[3].contains("i64"),
        "expected inferred i64 hover for fib: {}",
        responses[3]
    );
    assert!(
        responses[4].contains("pyc:") && responses[4].contains("i64"),
        "expected optimization remark inlayHint for fib: {}",
        responses[4]
    );
    assert!(
        responses[5].contains("\"name\":\"fib\"") && responses[5].contains("\"name\":\"Point\""),
        "expected fib and Point document symbols: {}",
        responses[5]
    );
    assert!(responses[6].contains("\"id\":5") && responses[6].contains("\"result\":null"));

    eprintln!("[phase45] pyc-lsp JSON-RPC 2.0 roundtrip PASSED (7/7 messages verified)");
    Ok(())
}

#[test]
fn phase45_deterministic_reproducible_builds_sha256_identity() -> Result<(), String> {
    let dir = make_temp_dir("reproducible")?;
    let dir_a = dir.join("workspace_alpha_build_1");
    let dir_b = dir.join("nested_workspace_beta_build_2");
    std::fs::create_dir_all(&dir_a).map_err(|e| format!("mkdir a: {e}"))?;
    std::fs::create_dir_all(&dir_b).map_err(|e| format!("mkdir b: {e}"))?;

    let helper_src = "def sq_sum(n: int) -> int:\n    s = 0\n    for i in range(n):\n        s += i * i\n    return s\n";
    let main_src = "import helper\nprint(helper.sq_sum(25))\n";

    for d in [&dir_a, &dir_b] {
        std::fs::write(d.join("helper.py"), helper_src)
            .map_err(|e| format!("write helper: {e}"))?;
        std::fs::write(d.join("app.py"), main_src).map_err(|e| format!("write app: {e}"))?;
    }

    let pyc_bin = env!("CARGO_BIN_EXE_pyc-cli");

    for backend in ["cranelift", "llvm"] {
        let exe_a = dir_a.join(format!("app_{backend}"));
        let exe_b = dir_b.join(format!("app_{backend}"));

        for (src_dir, exe) in [(&dir_a, &exe_a), (&dir_b, &exe_b)] {
            let build = Command::new(pyc_bin)
                .arg("build")
                .arg("--reproducible")
                .arg("-g")
                .arg("--backend")
                .arg(backend)
                .arg("-o")
                .arg(exe)
                .arg(src_dir.join("app.py"))
                .output()
                .map_err(|e| format!("[{backend}] failed running pyc build: {e}"))?;
            assert!(
                build.status.success(),
                "[{backend}] pyc build --reproducible failed:\n{}",
                String::from_utf8_lossy(&build.stderr)
            );
        }

        let bytes_a = std::fs::read(&exe_a).map_err(|e| format!("read exe_a: {e}"))?;
        let bytes_b = std::fs::read(&exe_b).map_err(|e| format!("read exe_b: {e}"))?;
        let hash_a = sha256_file(&exe_a)?;
        let hash_b = sha256_file(&exe_b)?;
        assert_eq!(
            hash_a,
            hash_b,
            "[{backend}] reproducible executables differed across build directories (len_a={}, len_b={})",
            bytes_a.len(),
            bytes_b.len()
        );
        assert_eq!(
            bytes_a, bytes_b,
            "[{backend}] binary bytes must match bit-for-bit"
        );

        let run_out = Command::new(&exe_a)
            .output()
            .map_err(|e| format!("[{backend}] exec failed: {e}"))?;
        assert!(run_out.status.success());
        assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "4900");

        eprintln!(
            "[phase45] reproducible build [{backend}] BIT-FOR-BIT IDENTICAL: sha256={hash_a} ({} bytes)",
            bytes_a.len()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn phase45_pyc_profile_flamegraph_perf_map_and_ci_workflows() -> Result<(), String> {
    let root = ws_root()?;
    let dir = make_temp_dir("profile")?;
    let script = dir.join("workload.py");
    let folded = dir.join("workload.folded");
    let perf_map = dir.join("workload.map");

    std::fs::write(
        &script,
        "def compute(n: int) -> int:\n    s = 0\n    for i in range(n):\n        s += (i * 3) % 17\n    return s\nprint(compute(50000))\n",
    )
    .map_err(|e| format!("write workload.py: {e}"))?;

    let pyc_bin = env!("CARGO_BIN_EXE_pyc-cli");
    let out = Command::new(pyc_bin)
        .arg("profile")
        .arg("--runs")
        .arg("2")
        .arg("--folded")
        .arg(&folded)
        .arg("--perf-map")
        .arg(&perf_map)
        .arg(&script)
        .output()
        .map_err(|e| format!("failed invoking pyc profile: {e}"))?;
    assert!(
        out.status.success(),
        "pyc profile failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("profiled") && stdout.contains("runs=2"),
        "unexpected pyc profile summary: {stdout}"
    );

    let folded_txt = std::fs::read_to_string(&folded)
        .map_err(|e| format!("failed reading folded stacks: {e}"))?;
    assert!(
        folded_txt.contains("pyc_pipeline;aot_compile "),
        "folded stacks missing compile phase:\n{folded_txt}"
    );
    assert!(
        folded_txt.contains("main;workload.py;"),
        "folded stacks missing function frames:\n{folded_txt}"
    );

    let map_txt =
        std::fs::read_to_string(&perf_map).map_err(|e| format!("failed reading perf map: {e}"))?;
    assert!(
        map_txt.contains(" main\n") && map_txt.contains("pyc_main_fn_"),
        "perf map missing main/pyc_main_fn_ symbols:\n{map_txt}"
    );

    // Validate multi-OS CI & SemVer release workflows exist and cover all required gates.
    let ci_yml = std::fs::read_to_string(root.join(".github/workflows/ci.yml"))
        .map_err(|e| format!("failed reading .github/workflows/ci.yml: {e}"))?;
    for req in [
        "ubuntu-latest",
        "macos-14",
        "windows-latest",
        "cargo fmt --all -- --check",
        "cargo clippy --workspace --all-targets -- -D warnings",
        "grand_phase44",
        "grand_phase45",
    ] {
        assert!(ci_yml.contains(req), "ci.yml missing '{req}'");
    }

    let rel_yml = std::fs::read_to_string(root.join(".github/workflows/release.yml"))
        .map_err(|e| format!("failed reading .github/workflows/release.yml: {e}"))?;
    for req in [
        "v*.*.*",
        "x86_64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "SHA256SUMS.txt",
    ] {
        assert!(rel_yml.contains(req), "release.yml missing '{req}'");
    }

    eprintln!(
        "[phase45] pyc profile + folded stacks ({} lines) + perf map ({} symbols) + CI/release workflows PASSED",
        folded_txt.lines().count(),
        map_txt.lines().count()
    );

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
