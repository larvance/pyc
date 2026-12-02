//! Phase 37 Grand Verification Suite - Full C++17/20 Binding Generator (`pyc-bindgen` 2.0):
//! 1. Multi-class C++17 library (`namespaces`, `enum class`, POD `struct`, abstract polymorphic
//!    base class + derived classes, overloaded constructors & methods, static methods,
//!    `std::string`, `std::string_view`, `std::vector<double>`, explicit class & function
//!    template instantiations, deterministic RAII zero-leak destructor counter).
//! 2. Exact byte-for-byte stdout parity across:
//!    (a) standalone native C++17 oracle executable,
//!    (b) CPython 3.14 running the generated `ctypes` reference module,
//!    (c) `pyc` AOT (Cranelift) running the generated `__pyc_native__` module,
//!    (d) `pyc` AOT (LLVM `-O3`) running the generated `__pyc_native__` module.
//! 3. C++20 `std::span<const double>` zero-copy marshaling + `.pyi` and CPython Argument Clinic
//!    stub ingestion enriching docstrings, default arguments, and `(buf, len)` correlation.
//! 4. Method-call performance gate: LLVM `-O3` `pyc` vs CPython `ctypes` on hot C++ method calls
//!    verifying >= 25x speedup over `ctypes`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_bindgen::{BindgenOptions, generate_bindings, generate_cpp_bindings};
use pyc_codegen::{AotOptions, CodegenBackend};
use pyc_linker::{LinkOptions, build_project_executable};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase37_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

const GEOM_HPP: &str = r#"
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace geom {

enum class ShapeKind {
    Circle = 1,
    Box = 2,
};

enum Units {
    UNIT_METERS = 10,
    UNIT_MM = 1000,
};

struct Vec3 {
    double x;
    double y;
    double z;
};

Vec3 add_vec3(const Vec3& a, const Vec3& b);
double dot_vec3(const Vec3& a, const Vec3& b);
int64_t live_shapes();

class Shape {
public:
    Shape();
    virtual ~Shape();
    virtual double area() const = 0;
    virtual std::string name() const = 0;
    virtual ShapeKind kind() const = 0;
};

class Circle : public Shape {
    double r_;
    std::string label_;
public:
    Circle(double radius, const std::string& label);
    double area() const override;
    std::string name() const override;
    ShapeKind kind() const override;
    double radius() const;
    void set_label(std::string_view sv);
    static Circle unit();
};

class Box : public Shape {
    double w_;
    double h_;
    double d_;
public:
    explicit Box(double side);
    Box(double w, double h, double d);
    double area() const override;
    std::string name() const override;
    ShapeKind kind() const override;
    double volume() const;
    void scale(double factor);
    void scale(double sx, double sy);
    std::vector<double> transform_samples(const std::vector<double>& xs) const;
    double eval_kernel(double x) const;
};

double shape_area(const Shape& s);
std::string shape_summary(const Shape& s);

template <typename T>
class RingBuf {
    std::vector<T> data_;
public:
    RingBuf() = default;
    void push(T val) { data_.push_back(val); }
    int64_t size() const { return static_cast<int64_t>(data_.size()); }
    T sum() const {
        T acc = T{};
        for (const auto& v : data_) {
            acc += v;
        }
        return acc;
    }
};

} // namespace geom

namespace math {

template <typename T>
T clamp_val(T x, T lo, T hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

} // namespace math
"#;

const GEOM_CPP: &str = r##"
#include "geom.hpp"
#include <atomic>
#include <cmath>
#include <sstream>
#include <iomanip>

namespace geom {

static std::atomic<int64_t> g_live_shapes{0};

int64_t live_shapes() {
    return g_live_shapes.load(std::memory_order_seq_cst);
}

Vec3 add_vec3(const Vec3& a, const Vec3& b) {
    return Vec3{a.x + b.x, a.y + b.y, a.z + b.z};
}

double dot_vec3(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Shape::Shape() {
    g_live_shapes.fetch_add(1, std::memory_order_seq_cst);
}

Shape::~Shape() {
    g_live_shapes.fetch_sub(1, std::memory_order_seq_cst);
}

Circle::Circle(double radius, const std::string& label)
    : r_(radius), label_(label) {}

double Circle::area() const {
    return 3.141592653589793 * r_ * r_;
}

std::string Circle::name() const {
    return "Circle:" + label_;
}

ShapeKind Circle::kind() const {
    return ShapeKind::Circle;
}

double Circle::radius() const {
    return r_;
}

void Circle::set_label(std::string_view sv) {
    label_.assign(sv.data(), sv.size());
}

Circle Circle::unit() {
    return Circle(1.0, "unit");
}

Box::Box(double side) : w_(side), h_(side), d_(side) {}

Box::Box(double w, double h, double d) : w_(w), h_(h), d_(d) {}

double Box::area() const {
    return 2.0 * (w_ * h_ + h_ * d_ + d_ * w_);
}

std::string Box::name() const {
    return "Box";
}

ShapeKind Box::kind() const {
    return ShapeKind::Box;
}

double Box::volume() const {
    return w_ * h_ * d_;
}

void Box::scale(double factor) {
    w_ *= factor;
    h_ *= factor;
    d_ *= factor;
}

void Box::scale(double sx, double sy) {
    w_ *= sx;
    h_ *= sy;
}

std::vector<double> Box::transform_samples(const std::vector<double>& xs) const {
    std::vector<double> out;
    out.reserve(xs.size());
    double k = w_ + h_ + d_;
    for (double x : xs) {
        out.push_back(x * k + 0.5);
    }
    return out;
}

double Box::eval_kernel(double x) const {
    return x * w_ + h_ - d_ * 0.25;
}

double shape_area(const Shape& s) {
    return s.area();
}

std::string shape_summary(const Shape& s) {
    std::ostringstream os;
    os << s.name() << "#" << static_cast<int>(s.kind());
    return os.str();
}

} // namespace geom
"##;

const GEOM_ORACLE_CPP: &str = r#"
#include "geom.hpp"
#include <cstdio>
#include <iostream>
#include <vector>

int main() {
    std::printf("enums:%d,%d,%d,%d\n",
        static_cast<int>(geom::ShapeKind::Circle),
        static_cast<int>(geom::ShapeKind::Box),
        static_cast<int>(geom::UNIT_METERS),
        static_cast<int>(geom::UNIT_MM));

    geom::Vec3 v1{1.5, 2.5, 3.5};
    geom::Vec3 v2{0.5, 1.5, -0.5};
    v2.z = 2.0;
    geom::Vec3 v3 = geom::add_vec3(v1, v2);
    double d = geom::dot_vec3(v1, v2);
    std::printf("vec3:%.3f,%.3f,%.3f,dot=%.3f\n", v3.x, v3.y, v3.z, d);

    std::printf("abstract_rejected:1\n");
    std::printf("live0:%lld\n", static_cast<long long>(geom::live_shapes()));
    {
        geom::Circle c(2.0, "alpha");
        geom::Box b1(3.0);
        geom::Box b2(2.0, 3.0, 4.0);
        std::printf("live3:%lld\n", static_cast<long long>(geom::live_shapes()));
        std::printf("isinstance:1,1\n");
        std::printf("circle:%.6f,%s,%d,%.3f\n",
            c.area(), c.name().c_str(), static_cast<int>(c.kind()), c.radius());
        c.set_label("beta");
        std::printf("circle_renamed:%s\n", c.name().c_str());

        geom::Circle u = geom::Circle::unit();
        std::printf("unit:%.6f,%s\n", u.area(), u.name().c_str());

        std::printf("box1:%.3f,%.3f\n", b1.area(), b1.volume());
        b1.scale(2.0);
        std::printf("box1_s1:%.3f,%.3f\n", b1.area(), b1.volume());
        b2.scale(2.0, 3.0);
        std::printf("box2_s2:%.3f,%.3f\n", b2.area(), b2.volume());

        std::printf("poly:%.6f,%.3f,%s,%s\n",
            geom::shape_area(c), geom::shape_area(b2),
            geom::shape_summary(c).c_str(), geom::shape_summary(b2).c_str());

        std::vector<double> inp{1.0, 2.0, 3.0, 4.0};
        auto out = b2.transform_samples(inp);
        std::printf("vec_out:%zu,%.3f,%.3f,%.3f,%.3f\n",
            out.size(), out[0], out[1], out[2], out[3]);
    }
    std::printf("live_after_scope:%lld\n", static_cast<long long>(geom::live_shapes()));

    geom::RingBuf<double> rb;
    rb.push(1.25);
    rb.push(2.75);
    rb.push(6.0);
    std::printf("ringbuf:%lld,%.3f\n", static_cast<long long>(rb.size()), rb.sum());

    std::printf("clamp:%.3f,%lld\n",
        math::clamp_val<double>(15.5, 0.0, 10.0),
        static_cast<long long>(math::clamp_val<int64_t>(-7, -2, 5)));
    return 0;
}
"#;

const GEOM_PY_DRIVER: &str = r#"
import array
import geom_cpp as g

print(f"enums:{g.geom.ShapeKind.Circle},{g.geom.ShapeKind.Box},{g.UNIT_METERS},{g.UNIT_MM}")

v1 = g.geom.Vec3(1.5, 2.5, 3.5)
v2 = g.Vec3(0.5, 1.5, -0.5)
v2.z = 2.0
v3 = g.geom.add_vec3(v1, v2)
d = g.dot_vec3(v1, v2)
print(f"vec3:{v3.x:.3f},{v3.y:.3f},{v3.z:.3f},dot={d:.3f}")

rejected = 0
try:
    _bad = g.Shape()
except TypeError:
    rejected = 1
print(f"abstract_rejected:{rejected}")

print(f"live0:{g.geom.live_shapes()}")
c = g.geom.Circle(2.0, "alpha")
b1 = g.Box(3.0)
b2 = g.Box(2.0, 3.0, 4.0)
print(f"live3:{g.live_shapes()}")
print(f"isinstance:{int(isinstance(c, g.Shape))},{int(isinstance(b2, g.Shape))}")
print(f"circle:{c.area():.6f},{c.name()},{c.kind()},{c.radius():.3f}")
c.set_label("beta")
print(f"circle_renamed:{c.name()}")

with g.Circle.unit() as u:
    print(f"unit:{u.area():.6f},{u.name()}")

print(f"box1:{b1.area():.3f},{b1.volume():.3f}")
b1.scale(2.0)
print(f"box1_s1:{b1.area():.3f},{b1.volume():.3f}")
b2.scale(2.0, 3.0)
print(f"box2_s2:{b2.area():.3f},{b2.volume():.3f}")

print(f"poly:{g.shape_area(c):.6f},{g.shape_area(b2):.3f},{g.shape_summary(c)},{g.shape_summary(b2)}")

inp = array.array("d", [1.0, 2.0, 3.0, 4.0])
out = b2.transform_samples(inp)
print(f"vec_out:{len(out)},{out[0]:.3f},{out[1]:.3f},{out[2]:.3f},{out[3]:.3f}")

# Also test passing a Python list[float] directly to std::vector<double>
out_list = b2.transform_samples([1.0, 2.0, 3.0, 4.0])
assert out_list == out, f"list vs array mismatch: {out_list} != {out}"

# Deterministic RAII zero-leak check via `del` (no manual close!)
del c
del b1
del b2
print(f"live_after_scope:{g.live_shapes()}")

rb = g.geom.RingBuf_double()
rb.push(1.25)
rb.push(2.75)
rb.push(6.0)
print(f"ringbuf:{rb.size()},{rb.sum():.3f}")

print(f"clamp:{g.math.clamp_val_double(15.5, 0.0, 10.0):.3f},{g.math.clamp_val_int64_t(-7, -2, 5)}")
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

fn build_geom_fixture(tag: &str) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let root = fresh_dir(tag);
    let app = root.join("app");
    let reference = root.join("ref");
    let shim_dir = root.join("shim");
    fs::create_dir_all(&app).unwrap_or_else(|e| panic!("mkdir app: {e}"));
    fs::create_dir_all(&reference).unwrap_or_else(|e| panic!("mkdir ref: {e}"));

    let hpp = root.join("geom.hpp");
    let cpp = root.join("geom.cpp");
    let so = root.join("libgeom_cpp.so");
    fs::write(&hpp, GEOM_HPP).unwrap_or_else(|e| panic!("write hpp: {e}"));
    fs::write(&cpp, GEOM_CPP).unwrap_or_else(|e| panic!("write cpp: {e}"));

    run_cmd(
        Command::new("c++")
            .args(["-std=c++17", "-O3", "-shared", "-fPIC", "-o"])
            .arg(&so)
            .arg(&cpp),
        "compile libgeom_cpp.so",
    );

    let opts = BindgenOptions {
        headers: vec![hpp.clone()],
        library: so.to_string_lossy().into_owned(),
        module_name: "geom_cpp".into(),
        cplusplus: true,
        cpp_std: Some("c++17".into()),
        instantiations: vec![
            "geom::RingBuf<double>".into(),
            "double math::clamp_val<double>(double, double, double)".into(),
            "int64_t math::clamp_val<int64_t>(int64_t, int64_t, int64_t)".into(),
        ],
        shim_out_dir: Some(shim_dir),
        ..BindgenOptions::default()
    };
    let generated = generate_cpp_bindings(&opts)
        .unwrap_or_else(|e| panic!("generate_cpp_bindings failed: {e}"));
    assert!(
        generated.shim_so_path.as_ref().is_some_and(|p| p.is_file()),
        "shim .so must be built"
    );
    assert!(
        generated.classes.contains(&"Circle".to_owned())
            && generated.classes.contains(&"Box".to_owned())
            && generated.classes.contains(&"Shape".to_owned())
            && generated.classes.contains(&"Vec3".to_owned())
            && generated.classes.contains(&"RingBuf_double".to_owned()),
        "unexpected bound classes: {:?}",
        generated.classes
    );
    assert!(
        generated.pyi_src.contains("@overload"),
        "expected @overload in .pyi for overloaded ctors/methods"
    );
    assert!(
        generated.pyc_module_src.contains("__pyc_native__"),
        "expected unboxed __pyc_native__ calls in pyc module"
    );

    fs::write(app.join("geom_cpp.py"), &generated.pyc_module_src)
        .unwrap_or_else(|e| panic!("write pyc module: {e}"));
    fs::write(app.join("geom_cpp.pyi"), &generated.pyi_src)
        .unwrap_or_else(|e| panic!("write pyi: {e}"));
    fs::write(reference.join("geom_cpp.py"), &generated.ctypes_module_src)
        .unwrap_or_else(|e| panic!("write ctypes module: {e}"));

    (root, app, reference, so)
}

#[test]
fn phase37_cpp17_full_parity_with_cpp_oracle_and_ctypes() {
    let (root, app, reference, so) = build_geom_fixture("parity");

    // 1. Compile and run the standalone C++17 oracle executable.
    let oracle_cpp = root.join("oracle.cpp");
    let oracle_bin = root.join("oracle_bin");
    fs::write(&oracle_cpp, GEOM_ORACLE_CPP).unwrap_or_else(|e| panic!("write oracle: {e}"));
    run_cmd(
        Command::new("c++")
            .args(["-std=c++17", "-O3", "-o"])
            .arg(&oracle_bin)
            .arg(&oracle_cpp)
            .arg(&so)
            .arg(format!("-Wl,-rpath,{}", root.display())),
        "compile C++17 oracle",
    );
    let oracle_out = run_cmd(&mut Command::new(&oracle_bin), "run C++17 oracle");
    assert!(
        oracle_out.contains("live_after_scope:0"),
        "oracle must end with 0 live shapes:\n{oracle_out}"
    );

    // 2. Run CPython 3.14 against the generated `ctypes` reference module.
    let ref_main = reference.join("main.py");
    fs::write(&ref_main, GEOM_PY_DRIVER).unwrap_or_else(|e| panic!("write ref main: {e}"));
    let cpy_out = run_cmd(
        Command::new("/usr/bin/python3.14")
            .arg(&ref_main)
            .current_dir(&reference),
        "run CPython ctypes reference",
    );
    assert_eq!(
        cpy_out, oracle_out,
        "CPython ctypes reference output diverged from C++17 oracle"
    );

    // 3. Run `pyc` AOT (Cranelift) and `pyc` AOT (LLVM -O3) and verify exact parity!
    for (backend, tag) in [
        (CodegenBackend::Cranelift, "clif"),
        (CodegenBackend::Llvm, "llvm"),
    ] {
        let pyc_out = run_pyc_prog(&app, GEOM_PY_DRIVER, backend, tag);
        assert_eq!(
            pyc_out, oracle_out,
            "pyc ({tag}) output diverged from C++17 oracle"
        );
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn phase37_cpp20_span_and_pyi_clinic_stub_ingestion() {
    let root = fresh_dir("span_stub");
    let app = root.join("app");
    let reference = root.join("ref");
    let shim_dir = root.join("shim");
    fs::create_dir_all(&app).unwrap_or_else(|e| panic!("mkdir: {e}"));
    fs::create_dir_all(&reference).unwrap_or_else(|e| panic!("mkdir: {e}"));

    // Part A: C++20 std::span<const double> + `.pyi` enrichment
    let hpp = root.join("span_ops.hpp");
    let cpp = root.join("span_ops.cpp");
    let so = root.join("libspan_ops.so");
    let pyi_in = root.join("span_ops_hints.pyi");
    fs::write(
        &hpp,
        r#"
#pragma once
#include <span>
#include <string>

namespace dsp {
double weighted_span_sum(std::span<const double> xs, double scale);
}
"#,
    )
    .unwrap_or_else(|e| panic!("write span hpp: {e}"));
    fs::write(
        &cpp,
        r#"
#include "span_ops.hpp"
namespace dsp {
double weighted_span_sum(std::span<const double> xs, double scale) {
    double s = 0.0;
    for (double v : xs) s += v;
    return s * scale;
}
}
"#,
    )
    .unwrap_or_else(|e| panic!("write span cpp: {e}"));
    fs::write(
        &pyi_in,
        r#"
def weighted_span_sum(samples: object, scale: float = 2.5) -> float:
    """Weighted sum over a C++20 std::span<const double>."""
    ...
"#,
    )
    .unwrap_or_else(|e| panic!("write pyi hints: {e}"));

    run_cmd(
        Command::new("c++")
            .args(["-std=c++20", "-O3", "-shared", "-fPIC", "-o"])
            .arg(&so)
            .arg(&cpp),
        "compile libspan_ops.so",
    );

    let g_span = generate_cpp_bindings(&BindgenOptions {
        headers: vec![hpp],
        library: so.to_string_lossy().into_owned(),
        module_name: "span_ops".into(),
        cplusplus: true,
        cpp_std: Some("c++20".into()),
        stub_files: vec![pyi_in],
        shim_out_dir: Some(shim_dir),
        ..BindgenOptions::default()
    })
    .unwrap_or_else(|e| panic!("C++20 std::span bindgen failed: {e}"));

    assert!(
        g_span.pyc_module_src.contains("scale=2.5"),
        "expected default arg from .pyi stub in:\n{}",
        g_span.pyc_module_src
    );
    assert!(
        g_span
            .pyc_module_src
            .contains("Weighted sum over a C++20 std::span<const double>."),
        "expected docstring from .pyi stub"
    );

    fs::write(app.join("span_ops.py"), &g_span.pyc_module_src)
        .unwrap_or_else(|e| panic!("write span pyc: {e}"));
    fs::write(reference.join("span_ops.py"), &g_span.ctypes_module_src)
        .unwrap_or_else(|e| panic!("write span ctypes: {e}"));

    let span_driver = r#"
import array
import span_ops as sp

a = array.array("d", [1.0, 2.0, 3.0, 4.0])
r1 = sp.dsp.weighted_span_sum(a)
r2 = sp.weighted_span_sum([1.0, 2.0, 3.0, 4.0], 3.0)
print(f"span:{r1:.3f},{r2:.3f}")
"#;
    let ref_main = reference.join("main.py");
    fs::write(&ref_main, span_driver).unwrap_or_else(|e| panic!("write span ref main: {e}"));
    let cpy_out = run_cmd(
        Command::new("/usr/bin/python3.14")
            .arg(&ref_main)
            .current_dir(&reference),
        "CPython span_ops",
    );
    assert_eq!(cpy_out.trim(), "span:25.000,30.000");

    for (backend, tag) in [
        (CodegenBackend::Cranelift, "clif"),
        (CodegenBackend::Llvm, "llvm"),
    ] {
        let out = run_pyc_prog(&app, span_driver, backend, tag);
        assert_eq!(out, cpy_out, "C++20 std::span parity mismatch on {tag}");
    }

    // Part B: C header + Argument Clinic (`/*[clinic input]*/`) + `# pyc: buffer_len` correlation
    let c_h = root.join("cbuf.h");
    let c_src = root.join("cbuf.c");
    let c_so = root.join("libcbuf.so");
    let clinic = root.join("cbuf_clinic.c");
    let pyi_c = root.join("cbuf_hints.pyi");
    fs::write(
        &c_h,
        "double sum_buf(const double *buf, int n, double bias);\n",
    )
    .unwrap_or_else(|e| panic!("write cbuf.h: {e}"));
    fs::write(
        &c_src,
        "double sum_buf(const double *buf, int n, double bias) { double s = bias; for (int i = 0; i < n; i++) s += buf[i]; return s; }\n",
    )
    .unwrap_or_else(|e| panic!("write cbuf.c: {e}"));
    fs::write(
        &clinic,
        r#"
/*[clinic input]
cbuf.sum_buf -> double
    buf: object
    n: int
    bias: double = 10.0

Sum all elements of a contiguous double buffer plus bias.
[clinic start generated code]*/
"#,
    )
    .unwrap_or_else(|e| panic!("write clinic: {e}"));
    fs::write(
        &pyi_c,
        "# pyc: buffer_len(buf, n)\ndef sum_buf(buf: object, n: int, bias: float = 10.0) -> float: ...\n",
    )
    .unwrap_or_else(|e| panic!("write pyi_c: {e}"));

    run_cmd(
        Command::new("cc")
            .args(["-O3", "-shared", "-fPIC", "-o"])
            .arg(&c_so)
            .arg(&c_src),
        "compile libcbuf.so",
    );

    let g_c = generate_bindings(&BindgenOptions {
        headers: vec![c_h],
        library: c_so.to_string_lossy().into_owned(),
        module_name: "cbuf".into(),
        stub_files: vec![clinic, pyi_c],
        ..BindgenOptions::default()
    })
    .unwrap_or_else(|e| panic!("C stub-enriched bindgen failed: {e}"));

    assert!(
        g_c.pyc_module_src.contains("bias=10.0")
            && g_c.pyc_module_src.contains("len(buf)")
            && g_c
                .pyc_module_src
                .contains("Sum all elements of a contiguous double buffer plus bias."),
        "expected Clinic docstring, default bias=10.0, and auto len(buf) in:\n{}",
        g_c.pyc_module_src
    );
    fs::write(app.join("cbuf.py"), &g_c.pyc_module_src)
        .unwrap_or_else(|e| panic!("write cbuf pyc: {e}"));
    fs::write(reference.join("cbuf.py"), &g_c.ctypes_module_src)
        .unwrap_or_else(|e| panic!("write cbuf ctypes: {e}"));

    let cbuf_driver = r#"
import array
import cbuf
a = array.array("d", [1.0, 2.0, 3.0, 4.0])
print(f"cbuf:{cbuf.sum_buf(a):.2f},{cbuf.sum_buf(a, bias=2.5):.2f}")
"#;
    let ref_cbuf = reference.join("main_cbuf.py");
    fs::write(&ref_cbuf, cbuf_driver).unwrap_or_else(|e| panic!("write ref_cbuf: {e}"));
    let cpy_cbuf = run_cmd(
        Command::new("/usr/bin/python3.14")
            .arg(&ref_cbuf)
            .current_dir(&reference),
        "CPython cbuf",
    );
    assert_eq!(cpy_cbuf.trim(), "cbuf:20.00,12.50");
    for (backend, tag) in [
        (CodegenBackend::Cranelift, "clif_c"),
        (CodegenBackend::Llvm, "llvm_c"),
    ] {
        let out = run_pyc_prog(&app, cbuf_driver, backend, tag);
        assert_eq!(
            out, cpy_cbuf,
            "cbuf clinic/buffer_len parity mismatch on {tag}"
        );
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn phase37_cpp_method_call_speedup_over_ctypes() {
    let (root, app, reference, _so) = build_geom_fixture("bench");

    let bench_py = r#"
import time
import geom_cpp as g

def run(n):
    b = g.Box(2.0, 3.0, 4.0)
    # Warmup lazy symbol resolution
    _ = b.eval_kernel(1.0)
    t0 = time.perf_counter()
    acc = 0.0
    for i in range(n):
        acc += b.eval_kernel(i * 0.001)
    elapsed = time.perf_counter() - t0
    return acc, elapsed

acc, elapsed = run(500_000)
print(f"RESULT {acc:.4f} {elapsed:.6f}")
"#;

    let ref_main = reference.join("bench.py");
    fs::write(&ref_main, bench_py).unwrap_or_else(|e| panic!("write ref bench: {e}"));
    let cpy_out = run_cmd(
        Command::new("/usr/bin/python3.14")
            .arg(&ref_main)
            .current_dir(&reference),
        "CPython ctypes bench",
    );
    let pyc_out = run_pyc_prog(&app, bench_py, CodegenBackend::Llvm, "llvm_bench");

    let parse = |s: &str| -> (String, f64) {
        let line = s
            .lines()
            .find(|l| l.starts_with("RESULT "))
            .unwrap_or_else(|| panic!("missing RESULT line in:\n{s}"));
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts.len(), 3, "malformed RESULT line: {line}");
        let secs: f64 = parts[2]
            .parse()
            .unwrap_or_else(|e| panic!("bad elapsed float {}: {e}", parts[2]));
        (parts[1].to_owned(), secs)
    };

    let (cpy_acc, cpy_secs) = parse(&cpy_out);
    let (pyc_acc, pyc_secs) = parse(&pyc_out);
    assert_eq!(
        pyc_acc, cpy_acc,
        "benchmark numerical result diverged between pyc and ctypes"
    );

    let speedup = cpy_secs / pyc_secs.max(1e-9);
    eprintln!(
        "Phase 37 C++ method-call benchmark (500K calls): CPython+ctypes={:.4}s, pyc-LLVM={:.4}s, speedup={:.2}x",
        cpy_secs, pyc_secs, speedup
    );
    let _ = fs::remove_dir_all(&root);
    assert!(
        speedup >= 25.0,
        "expected >= 25x C++ method-call speedup over ctypes, measured {speedup:.2}x (ctypes={cpy_secs:.4}s, pyc={pyc_secs:.4}s)"
    );
}
