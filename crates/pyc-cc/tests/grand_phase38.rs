//! Phase 38 Grand Verification Suite - Hybrid Complete Cython (`.pyx` / `.pxd`) Native Compiler (`pyc-cc` 2.0):
//! 1. `.pxd` + `.pyx` compilation routing `cdef class`, 1D/2D typed memoryviews (`double[:]`,
//!    `double[:, :]`, `const double[::1]`), `for ... from`, directives, and `prange` directly to
//!    native `pyc-ir`, while compiling `cdef struct`, `cdef union`, `cdef enum`, `ctypedef`,
//!    raw pointers (`&x`, `p.field` -> `p->field`), fixed C arrays, `sizeof(...)`, and
//!    `cdef extern from "<math.h>"` into a clean-room zero-`libpython` C99 shared library called
//!    via unboxed `__pyc_native__`.
//! 2. Exact byte-for-byte parity vs a pure-Python reference on CPython 3.14 across BOTH
//!    Cranelift and LLVM `-O3`.
//! 3. Performance gates on LLVM `-O3`:
//!    - 4-thread `prange` multi-core scaling >= 2.5x vs 1-thread `prange`,
//!    - >= 30x speedup over pure Python on CPython 3.14.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_cc::{PyxCompileRequest, compile_pyx};
use pyc_codegen::{AotOptions, CodegenBackend};
use pyc_linker::{LinkOptions, build_project_executable};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase38_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

const PHYSICS_PXD: &str = r#"
ctypedef double real_t

cdef enum SimMode:
    MODE_EULER = 1
    MODE_VERLET = 2

cdef struct Vec2:
    real_t x
    real_t y

cdef union Bits64:
    double f
    uint64_t u

cdef extern from "<math.h>":
    double hypot(double x, double y) nogil
    double sin(double x) nogil
"#;

const SIM_PYX: &str = r#"
# cython: boundscheck=False, wraparound=False, cdivision=True
from physics_defs cimport real_t, SimMode, Vec2, Bits64, hypot, sin
from libc.math cimport sqrt
from cython.parallel cimport prange

cdef class Particle:
    cdef public double x, y, vx, vy
    cdef readonly int pid

    def __cinit__(self, int pid, double x, double y, double vx, double vy):
        self.pid = pid
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy

    cpdef void step(self, double dt):
        self.x = self.x + self.vx * dt
        self.y = self.y + self.vy * dt

    cpdef double speed(self):
        return sqrt(self.vx * self.vx + self.vy * self.vy)

@cython.boundscheck(False)
@cython.wraparound(False)
def dot_mv(const double[::1] a, const double[::1] b):
    cdef Py_ssize_t i, n = a.shape[0]
    cdef double acc = 0.0
    for i from 0 <= i < n:
        acc += a[i] * b[i]
    return acc

@cython.boundscheck(False)
@cython.wraparound(False)
def stencil_2d(double[:, :] grid, double[:, :] out):
    cdef Py_ssize_t rows = grid.shape[0]
    cdef Py_ssize_t cols = grid.shape[1]
    cdef Py_ssize_t i, j
    cdef double total = 0.0
    for i from 1 <= i < rows - 1:
        for j from 1 <= j < cols - 1:
            out[i, j] = 0.25 * (grid[i - 1, j] + grid[i + 1, j] + grid[i, j - 1] + grid[i, j + 1])
            total += out[i, j]
    return total

cdef double vec2_norm(Vec2* p) nogil:
    return hypot(p.x, p.y)

cpdef double sum_vec2_norms(double* xs, double* ys, int n, int mode):
    cdef Vec2 pts[8]
    cdef Vec2* ptr
    cdef int i, k
    cdef double total = 0.0
    cdef double factor = 1.0
    if mode == MODE_VERLET:
        factor = 2.0
    for i from 0 <= i < n:
        k = i % 8
        pts[k].x = xs[i]
        pts[k].y = ys[i]
        ptr = &pts[k]
        total += vec2_norm(ptr) * factor
    return total

cpdef int64_t inspect_c_layout(double x):
    cdef Bits64 b
    b.f = x
    cdef int64_t sz = <int64_t>sizeof(Vec2)
    return sz * 1000 + <int64_t>(b.u & 0xFF)

cpdef double extern_trig_sum(int n):
    cdef int i
    cdef double s = 0.0
    with nogil:
        for i from 0 <= i < n:
            s += sin(<double>i * 0.01)
    return s

def prange_leibniz_pi(int n, int threads):
    cdef int i
    cdef double acc = 0.0
    cdef double inv
    for i in prange(n, nogil=True, num_threads=threads):
        inv = 1.0 / (2.0 * i + 1.0)
        if i % 2 == 0:
            acc += inv
        else:
            acc -= inv
    return 4.0 * acc

def prange_fill_squares(double[:] out, int threads):
    cdef Py_ssize_t i, n = out.shape[0]
    for i in prange(n, nogil=True, num_threads=threads):
        out[i] = (i + 1) * 0.5 * (i + 1)
"#;

const PURE_PY_REF: &str = r#"
import math
import struct

MODE_EULER = 1
MODE_VERLET = 2

class Particle:
    __slots__ = ("x", "y", "vx", "vy", "_pid")
    def __init__(self, pid, x, y, vx, vy):
        self._pid = int(pid)
        self.x = float(x)
        self.y = float(y)
        self.vx = float(vx)
        self.vy = float(vy)
    @property
    def pid(self):
        return self._pid
    def step(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
    def speed(self):
        return math.sqrt(self.vx * self.vx + self.vy * self.vy)

def dot_mv(a, b):
    acc = 0.0
    for i in range(len(a)):
        acc += a[i] * b[i]
    return acc

def stencil_2d(grid, out):
    if isinstance(grid, memoryview) and grid.ndim == 2:
        rows, cols = grid.shape[0], grid.shape[1]
        gf = grid.cast("B").cast("d")
        of = out.cast("B").cast("d")
        total = 0.0
        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                v = 0.25 * (gf[(i - 1) * cols + j] + gf[(i + 1) * cols + j] + gf[i * cols + j - 1] + gf[i * cols + j + 1])
                of[i * cols + j] = v
                total += v
        return total
    rows = len(grid)
    cols = len(grid[0])
    total = 0.0
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            v = 0.25 * (grid[i - 1][j] + grid[i + 1][j] + grid[i][j - 1] + grid[i][j + 1])
            out[i][j] = v
            total += v
    return total

def sum_vec2_norms(xs, ys, n, mode):
    factor = 2.0 if mode == MODE_VERLET else 1.0
    total = 0.0
    for i in range(n):
        total += math.hypot(xs[i], ys[i]) * factor
    return total

def inspect_c_layout(x):
    u = struct.unpack("<Q", struct.pack("<d", float(x)))[0]
    return 16 * 1000 + (u & 0xFF)

def extern_trig_sum(n):
    s = 0.0
    for i in range(n):
        s += math.sin(i * 0.01)
    return s

def prange_leibniz_pi(n, threads):
    acc = 0.0
    for i in range(n):
        inv = 1.0 / (2.0 * i + 1.0)
        if i % 2 == 0:
            acc += inv
        else:
            acc -= inv
    return 4.0 * acc

def prange_fill_squares(out, threads):
    for i in range(len(out)):
        out[i] = (i + 1) * 0.5 * (i + 1)
"#;

const PARITY_DRIVER: &str = r#"
import array
import sim_cy as s

# 1. cdef class Particle + readonly enforcement
p = s.Particle(42, 1.0, 2.0, 3.0, 4.0)
ro_blocked = 0
try:
    p.pid = 99
except AttributeError:
    ro_blocked = 1
for _ in range(10):
    p.step(0.5)
print(f"particle:{p.pid},{ro_blocked},{p.x:.3f},{p.y:.3f},{p.speed():.3f}")

# 2. 1D memoryview (`const double[::1]`)
a1 = array.array("d", [1.5, 2.5, 3.5, 4.5])
b1 = array.array("d", [2.0, 4.0, 6.0, 8.0])
print(f"dot1d:{s.dot_mv(a1, b1):.4f}")

# 3. 2D memoryview stencil (`double[:, :]`) via real 2D memoryview AND nested list
H, W = 6, 6
raw_g = array.array("d", [float((i * W + j) % 11) for i in range(H) for j in range(W)])
raw_o = array.array("d", [0.0] * (H * W))
mv_g = memoryview(raw_g).cast("B").cast("d", (H, W))
mv_o = memoryview(raw_o).cast("B").cast("d", (H, W))
t_mv = s.stencil_2d(mv_g, mv_o)
print(f"stencil_mv:{t_mv:.6f},{mv_o[2, 3]:.6f},{mv_o[4, 4]:.6f}")

lst_g = [[float((i * W + j) % 11) for j in range(W)] for i in range(H)]
lst_o = [[0.0] * W for _ in range(H)]
t_lst = s.stencil_2d(lst_g, lst_o)
print(f"stencil_lst:{t_lst:.6f},{lst_o[2][3]:.6f},{lst_o[4][4]:.6f}")

# 4. C99 shim: cdef struct, pointer auto-deref, fixed C array, sizeof, union, enum, cdef extern from <math.h>
xs = array.array("d", [3.0, 5.0, 8.0, 7.0, 9.0, 12.0, 20.0, 15.0, 6.0, 1.0])
ys = array.array("d", [4.0, 12.0, 15.0, 24.0, 40.0, 5.0, 21.0, 8.0, 8.0, 0.0])
print(f"norms:{s.sum_vec2_norms(xs, ys, 10, s.MODE_EULER):.6f},{s.sum_vec2_norms(xs, ys, 10, s.MODE_VERLET):.6f}")
print(f"layout:{s.inspect_c_layout(3.25)}")
print(f"trig:{s.extern_trig_sum(500):.6f}")

# 5. Parallel prange reduction (1 thread vs 4 threads) and parallel buffer fill
pi1 = s.prange_leibniz_pi(20000, 1)
pi4 = s.prange_leibniz_pi(20000, 4)
assert abs(pi1 - pi4) < 1e-12, f"prange mismatch: {pi1} vs {pi4}"
print(f"pi:{pi4:.8f}")

buf = [0.0] * 100
s.prange_fill_squares(buf, 4)
print(f"fill:{buf[0]:.2f},{buf[9]:.2f},{buf[99]:.2f}")
"#;

fn run_cmd(cmd: &mut Command, label: &str) -> String {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("{label}: failed to launch: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "{label} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    stdout
}

fn run_pyc_prog(dir: &Path, main_src: &str, backend: CodegenBackend, tag: &str) -> String {
    let main_py = dir.join(format!("main_{tag}.py"));
    fs::write(&main_py, main_src).unwrap_or_else(|e| panic!("write main: {e}"));
    let exe = dir.join(format!("prog_{tag}"));
    let opts = LinkOptions {
        aot: AotOptions {
            backend,
            optimize_level: if matches!(backend, CodegenBackend::Llvm) {
                3
            } else {
                2
            },
            ..AotOptions::default()
        },
        search_paths: vec![dir.to_path_buf()],
        cache_dir: Some(dir.join(format!(".cache_{tag}"))),
        ..LinkOptions::default()
    };
    let rep = build_project_executable(&main_py, &exe, &opts)
        .unwrap_or_else(|e| panic!("AOT build failed for {tag}: {e}"));
    run_cmd(
        Command::new(&rep.exe_path)
            .current_dir(dir)
            .env("PYTHONPATH", dir),
        &format!("pyc binary {tag}"),
    )
}

#[test]
fn phase38_hybrid_cython_pxd_pyx_parity_both_backends() {
    let root = fresh_dir("parity");
    let src_dir = root.join("src");
    let pyc_dir = root.join("pyc_app");
    let ref_dir = root.join("ref_app");
    fs::create_dir_all(&src_dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
    fs::create_dir_all(&pyc_dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
    fs::create_dir_all(&ref_dir).unwrap_or_else(|e| panic!("mkdir: {e}"));

    let pxd_path = src_dir.join("physics_defs.pxd");
    let pyx_path = src_dir.join("sim_cy.pyx");
    fs::write(&pxd_path, PHYSICS_PXD).unwrap_or_else(|e| panic!("write pxd: {e}"));
    fs::write(&pyx_path, SIM_PYX).unwrap_or_else(|e| panic!("write pyx: {e}"));

    let out = compile_pyx(&PyxCompileRequest {
        source_path: Some(pyx_path),
        out_dir: pyc_dir.clone(),
        include_dirs: vec![src_dir.clone()],
        ..PyxCompileRequest::default()
    })
    .unwrap_or_else(|e| panic!("compile_pyx failed: {e}"));

    // Verify hybrid dual-path classification!
    assert!(
        out.cdef_classes.contains(&"Particle".to_owned()),
        "expected Particle in cdef_classes: {:?}",
        out.cdef_classes
    );
    assert!(
        out.direct_ir_functions.contains(&"dot_mv".to_owned())
            && out.direct_ir_functions.contains(&"stencil_2d".to_owned())
            && out
                .direct_ir_functions
                .contains(&"prange_leibniz_pi".to_owned()),
        "expected direct IR functions: {:?}",
        out.direct_ir_functions
    );
    assert!(
        out.c_shim_functions.contains(&"vec2_norm".to_owned())
            && out.c_shim_functions.contains(&"sum_vec2_norms".to_owned())
            && out
                .c_shim_functions
                .contains(&"inspect_c_layout".to_owned())
            && out.c_shim_functions.contains(&"extern_trig_sum".to_owned()),
        "expected C99 shim functions: {:?}",
        out.c_shim_functions
    );
    assert!(
        out.prange_functions
            .contains(&"prange_leibniz_pi".to_owned()),
        "expected prange function tracking: {:?}",
        out.prange_functions
    );

    // Verify compiled C99 shim `.so` exists and has ZERO `libpython` dependency!
    let so = out
        .c_shim_so
        .as_ref()
        .unwrap_or_else(|| panic!("expected compiled C99 shim .so"));
    assert!(so.is_file(), "shim .so missing: {}", so.display());
    let ldd = run_cmd(Command::new("ldd").arg(so), "ldd on pyx C99 shim");
    assert!(
        !ldd.contains("libpython"),
        "clean-room C99 shim must not link libpython:\n{ldd}"
    );

    // Run CPython 3.14 pure-Python oracle reference.
    fs::write(ref_dir.join("sim_cy.py"), PURE_PY_REF).unwrap_or_else(|e| panic!("write ref: {e}"));
    let ref_main = ref_dir.join("main.py");
    fs::write(&ref_main, PARITY_DRIVER).unwrap_or_else(|e| panic!("write ref main: {e}"));
    let expected = run_cmd(
        Command::new("/usr/bin/python3.14")
            .arg(&ref_main)
            .current_dir(&ref_dir),
        "CPython 3.14 reference",
    );

    // Verify exact byte-for-byte parity on BOTH Cranelift and LLVM -O3!
    for (backend, tag) in [
        (CodegenBackend::Cranelift, "clif"),
        (CodegenBackend::Llvm, "llvm"),
    ] {
        let got = run_pyc_prog(&pyc_dir, PARITY_DRIVER, backend, tag);
        assert_eq!(got, expected, "Phase 38 Cython parity mismatch on {tag}");
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn phase38_prange_multicore_scaling_and_speedup_over_pure_python() {
    let root = fresh_dir("bench");
    let src_dir = root.join("src");
    let pyc_dir = root.join("pyc_app");
    let ref_dir = root.join("ref_app");
    fs::create_dir_all(&src_dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
    fs::create_dir_all(&pyc_dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
    fs::create_dir_all(&ref_dir).unwrap_or_else(|e| panic!("mkdir: {e}"));

    fs::write(src_dir.join("physics_defs.pxd"), PHYSICS_PXD)
        .unwrap_or_else(|e| panic!("write pxd: {e}"));
    let pyx_path = src_dir.join("sim_cy.pyx");
    fs::write(&pyx_path, SIM_PYX).unwrap_or_else(|e| panic!("write pyx: {e}"));

    let _ = compile_pyx(&PyxCompileRequest {
        source_path: Some(pyx_path),
        out_dir: pyc_dir.clone(),
        include_dirs: vec![src_dir],
        ..PyxCompileRequest::default()
    })
    .unwrap_or_else(|e| panic!("compile_pyx failed: {e}"));

    fs::write(ref_dir.join("sim_cy.py"), PURE_PY_REF).unwrap_or_else(|e| panic!("write ref: {e}"));

    // 1. Measure 1-thread vs 4-thread `prange` scaling in LLVM -O3 (40M Leibniz terms).
    let scale_driver = r#"
import time
import sim_cy as s

N = 40_000_000
# Warmup
_ = s.prange_leibniz_pi(1000, 4)

t0 = time.perf_counter()
pi1 = s.prange_leibniz_pi(N, 1)
t1 = time.perf_counter() - t0

t2 = time.perf_counter()
pi4 = s.prange_leibniz_pi(N, 4)
t4 = time.perf_counter() - t2

assert abs(pi1 - pi4) < 1e-10, f"prange result mismatch: {pi1} vs {pi4}"
print(f"SCALE {pi4:.10f} {t1:.6f} {t4:.6f}")
"#;
    let scale_out = run_pyc_prog(&pyc_dir, scale_driver, CodegenBackend::Llvm, "llvm_scale");
    let sline = scale_out
        .lines()
        .find(|l| l.starts_with("SCALE "))
        .unwrap_or_else(|| panic!("missing SCALE line:\n{scale_out}"));
    let sparts: Vec<&str> = sline.split_whitespace().collect();
    assert_eq!(sparts.len(), 4);
    let t1: f64 = sparts[2]
        .parse()
        .unwrap_or_else(|e| panic!("bad t1 {}: {e}", sparts[2]));
    let t4: f64 = sparts[3]
        .parse()
        .unwrap_or_else(|e| panic!("bad t4 {}: {e}", sparts[3]));
    let scaling = t1 / t4.max(1e-9);
    eprintln!(
        "Phase 38 prange scaling (40M terms, LLVM -O3): 1T={:.4}s, 4T={:.4}s, scaling={:.2}x",
        t1, t4, scaling
    );
    assert!(
        scaling >= 2.5,
        "expected >= 2.5x 4-thread prange scaling, got {scaling:.2}x (1T={t1:.4}s, 4T={t4:.4}s)"
    );

    // 2. Measure Cython (`prange` 4T + 2D stencil + C99 struct/pointer kernel) vs pure Python on CPython 3.14.
    let vs_py_driver = r#"
import array
import time
import sim_cy as s

H, W = 64, 64
raw_g = array.array("d", [float((i * W + j) % 17) for i in range(H) for j in range(W)])
raw_o = array.array("d", [0.0] * (H * W))
mv_g = memoryview(raw_g).cast("B").cast("d", (H, W))
mv_o = memoryview(raw_o).cast("B").cast("d", (H, W))

t0 = time.perf_counter()
pi_val = s.prange_leibniz_pi(4_000_000, 4)
st_acc = 0.0
for _ in range(25):
    st_acc += s.stencil_2d(mv_g, mv_o)
elapsed = time.perf_counter() - t0
print(f"VSPY {pi_val:.8f} {st_acc:.4f} {elapsed:.6f}")
"#;
    let ref_bench = ref_dir.join("bench_vspy.py");
    fs::write(&ref_bench, vs_py_driver).unwrap_or_else(|e| panic!("write ref bench: {e}"));
    let cpy_out = run_cmd(
        Command::new("/usr/bin/python3.14")
            .arg(&ref_bench)
            .current_dir(&ref_dir),
        "CPython pure-Python bench",
    );
    let pyc_out = run_pyc_prog(&pyc_dir, vs_py_driver, CodegenBackend::Llvm, "llvm_vspy");

    let parse_vspy = |s: &str| -> (String, String, f64) {
        let line = s
            .lines()
            .find(|l| l.starts_with("VSPY "))
            .unwrap_or_else(|| panic!("missing VSPY line:\n{s}"));
        let p: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(p.len(), 4);
        let secs: f64 = p[3]
            .parse()
            .unwrap_or_else(|e| panic!("bad elapsed {}: {e}", p[3]));
        (p[1].to_owned(), p[2].to_owned(), secs)
    };
    let (c_pi, c_st, c_secs) = parse_vspy(&cpy_out);
    let (p_pi, p_st, p_secs) = parse_vspy(&pyc_out);
    assert_eq!(p_pi, c_pi, "pi value mismatch");
    assert_eq!(p_st, c_st, "2D stencil total mismatch");

    let speedup = c_secs / p_secs.max(1e-9);
    eprintln!(
        "Phase 38 hybrid Cython vs pure Python: CPython={:.4}s, pyc-LLVM={:.4}s, speedup={:.2}x",
        c_secs, p_secs, speedup
    );
    let _ = fs::remove_dir_all(&root);
    assert!(
        speedup >= 30.0,
        "expected >= 30x speedup over pure Python, got {speedup:.2}x (CPython={c_secs:.4}s, pyc={p_secs:.4}s)"
    );
}
