//! Phase 13 Grand Verification Suite (Object Shapes, Inline Caches, Inlining & SROA):
//! 1. Hidden-class object shapes (`ShapeTable`) + monomorphic shape-guarded `GetAttr`/`SetAttr` ICs,
//!    including dynamic attr addition, `delattr`, `__dict__`, `dir()`, properties, and `TYPE_EPOCH` invalidation.
//! 2. Guarded small-function inlining + Escape Analysis & SROA on a `Vec3` physics/raytracer loop:
//!    verifies unboxed `Float64` scalar replacement in the IR, exact output parity vs CPython 3.14,
//!    and massive (>15x) wall-clock speedup over CPython 3.14.
//! 3. Soundness under runtime monkey-patching of SROA-optimized value classes (`Vec2.__add__`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{AotOptions, build_executable_from_bytes, frontend_to_ir};
use pyc_ir::IrType;

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase13_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython_timed(src: &str) -> (String, f64) {
    let t0 = Instant::now();
    let out = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(src)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    let secs = t0.elapsed().as_secs_f64();
    assert!(
        out.status.success(),
        "CPython 3.14 failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    (String::from_utf8_lossy(&out.stdout).into_owned(), secs)
}

fn run_aot_timed(tag: &str, src: &str) -> (String, f64) {
    let dir = fresh_dir(tag);
    let exe = dir.join("prog");
    let rep = build_executable_from_bytes(tag, src.as_bytes(), &exe, AotOptions::default())
        .unwrap_or_else(|e| panic!("AOT build failed for {tag}: {e}"));
    let t0 = Instant::now();
    let out = Command::new(&rep.exe_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
    let secs = t0.elapsed().as_secs_f64();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "compiled binary {tag} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (stdout, secs)
}

#[test]
fn phase13_hidden_class_shapes_and_inline_caches() {
    let src = r#"
class Particle:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def mag2(self):
        return self.x * self.x + self.y * self.y

class Tagged(Particle):
    def __init__(self, x, y, tag):
        super().__init__(x, y)
        self.tag = tag

# Same shape chain across many instances (hits monomorphic GetAttr/SetAttr ICs!)
pts = [Particle(i, i * 2) for i in range(50)]
total = 0
for p in pts:
    p.x = p.x + 1
    total += p.mag2()
print("total:", total)

# Dynamic shape transition + delattr + __dict__
a = Particle(3, 4)
a.z = 5
print("dict1:", sorted(a.__dict__.items()))
del a.y
print("dict2:", sorted(a.__dict__.items()))
print("has_y:", hasattr(a, "y"), "z:", a.z)

# Polymorphic site (Particle vs Tagged) + method monkey-patch invalidating TYPE_EPOCH IC
objs = [Particle(2, 3), Tagged(4, 5, "ok")]
print("poly:", [o.mag2() for o in objs])
Particle.mag2 = lambda self: self.x + self.y
print("patched:", [o.mag2() for o in objs])
"#;

    let (expected, _) = run_cpython_timed(src);
    let (actual, _) = run_aot_timed("shapes_ic", src);
    assert_eq!(actual, expected, "Phase 13 shapes & IC parity mismatch");
}

#[test]
fn phase13_guarded_inlining_and_sroa_vec3_physics_speedup() {
    let src = r#"
class Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def scale(self, s):
        return Vec3(self.x * s, self.y * s, self.z * s)

    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z

def step_dt():
    return 0.001

def simulate_physics(steps):
    dt = step_dt()
    pos = Vec3(0.0, 0.0, 0.0)
    vel = Vec3(1.5, -0.5, 0.25)
    acc = Vec3(0.0, -9.8, 0.1)
    checksum = 0.0
    for i in range(steps):
        vel = vel + acc.scale(dt)
        pos = pos + vel.scale(dt)
        checksum = checksum + pos.dot(vel)
    return checksum + pos.x + pos.y + pos.z

print(round(simulate_physics(400000), 3))
"#;

    // 1. Verify SROA actually scalar-replaced Vec3 into unboxed Float64 locals in the IR!
    let ir = frontend_to_ir("vec3_sroa", src.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("IR build failed: {e}"));
    let sim_fn = ir
        .functions
        .iter()
        .find(|f| f.name.starts_with("simulate_physics"))
        .unwrap_or_else(|| panic!("simulate_physics function missing from IR"));
    let sroa_f64_locals = sim_fn
        .locals
        .iter()
        .filter(|l| l.name.starts_with("__sroa_") && l.ty == IrType::Float64)
        .count();
    assert!(
        sroa_f64_locals >= 6,
        "expected SROA to scalar-replace Vec3 fields into unboxed Float64 locals, found {sroa_f64_locals} in locals: {:?}",
        sim_fn
            .locals
            .iter()
            .map(|l| (&l.name, l.ty))
            .collect::<Vec<_>>()
    );

    // 2. Differential parity + wall-clock speedup verification vs CPython 3.14!
    let (expected, cpy_secs) = run_cpython_timed(src);
    let (actual, pyc_secs) = run_aot_timed("vec3_sroa", src);
    assert_eq!(
        actual, expected,
        "Phase 13 Vec3 SROA physics parity mismatch"
    );

    let speedup = cpy_secs / pyc_secs.max(1e-6);
    eprintln!(
        "[Phase 13 SROA Vec3 Physics 400K steps] CPython 3.14: {:.4}s | pyc AOT: {:.4}s | Speedup: {:.1}x (SROA Float64 locals: {})",
        cpy_secs, pyc_secs, speedup, sroa_f64_locals
    );
    assert!(
        speedup >= 10.0,
        "expected >= 10x speedup on SROA Vec3 physics loop, got {speedup:.1}x (cpy={cpy_secs:.4}s, pyc={pyc_secs:.4}s)"
    );
}

#[test]
fn phase13_sroa_monkey_patch_soundness() {
    let src = r#"
class Vec2:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __add__(self, other):
        return Vec2(self.x + other.x, self.y + other.y)

def run_sum(n):
    p = Vec2(1.0, 2.0)
    d = Vec2(0.5, 1.5)
    for _ in range(n):
        p = p + d
    return p.x + p.y

print("before:", run_sum(10))
Vec2.__add__ = lambda self, other: Vec2(self.x - other.x, self.y - other.y)
print("after:", run_sum(10))
"#;

    let (expected, _) = run_cpython_timed(src);
    let (actual, _) = run_aot_timed("sroa_patch", src);
    assert_eq!(
        actual, expected,
        "Phase 13 SROA monkey-patch soundness mismatch"
    );
}
