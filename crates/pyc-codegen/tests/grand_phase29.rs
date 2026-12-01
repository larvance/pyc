//! Phase 29 Grand Verification Suite (`pyc-codegen`) — 4-Way Polymorphic Inline Caches (PIC),
//! Megamorphic Method/Attribute IC Table, Zero-`BoundMethod` `CallMethod`, `math.*` & Builtin
//! Intrinsics, Non-Escaping Tuple/List/Closure Elimination, and Multi-Yield / Chained Generator
//! Pipeline Fusion:
//! 1. Verifies 4-class polymorphic OOP dispatch (4-way PIC + zero-`BoundMethod` `CallMethod`),
//!    8-class megamorphic dispatch (overflowing 4-way PIC into the 4096-entry thread-local
//!    `MEGA_IC_TABLE`), shape transitions, runtime class monkey-patching (`TYPE_EPOCH` invalidation),
//!    instance method shadowing, `@property`, `@staticmethod`, `@classmethod`, `__getattr__`, and
//!    `__setattr__` on BOTH Cranelift and LLVM vs CPython 3.14.
//! 2. Verifies all 11 Phase 29 `math.*` intrinsics (`sin`, `cos`, `tan`, `exp`, `log`, `floor`,
//!    `ceil`, `fabs`, `fma`, `hypot`, `pow`) and builtin intrinsics (`abs`, `min`, `max`, `len`,
//!    `ord`, `chr`, `isinstance`, `list.append`) across normal inputs, NaN/Inf/BigInt/tie-breaking/
//!    Unicode/exception edge cases, and mid-run monkey-patching on BOTH Cranelift and LLVM vs
//!    CPython 3.14; plus structural LLVM IR assertions for `@llvm.*.f64` and Phase 29 fast helpers.
//! 3. Verifies non-escaping tuples (unpacking & loop-carried state), small fixed-size lists,
//!    non-escaping local closures (read-only & `nonlocal` captures), single-yield & multi-yield
//!    generators, filtered generator expressions, `break`/`continue`/exceptions, chained
//!    `sum(expr for x in gen(n))` pipelines, and mid-run generator/builtin monkey-patching on BOTH
//!    Cranelift and LLVM vs CPython 3.14; plus structural LLVM IR assertions verifying zero hot-path
//!    `@pyc_rt_make_generator` / `@pyc_rt_make_tuple` / `@pyc_rt_make_list` / `@pyc_rt_make_func`.
//! 4. Verifies measured LLVM `-O3` performance vs CPython 3.14 with exact stdout parity:
//!    - 4-class polymorphic visitor dispatch >= 5.0x
//!    - Chained generator pipeline `sum(x + 1 for x in squares(300000))` >= 10.0x
//!    - Math + builtin intrinsics loop >= 5.0x

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{
    AotOptions, CodegenBackend, LlvmStartupConfig, build_executable_from_bytes, frontend_to_ir,
};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase29_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython_file(py_path: &Path, cwd: &Path) -> (i32, String, String) {
    let out = Command::new("/usr/bin/python3.14")
        .arg(py_path)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn run_aot_file(
    tag: &str,
    py_path: &Path,
    cwd: &Path,
    backend: CodegenBackend,
) -> (i32, String, String) {
    let src = fs::read(py_path).unwrap_or_else(|e| panic!("read {}: {e}", py_path.display()));
    let exe = cwd.join(format!("prog_{tag}_{backend:?}"));
    let opts = AotOptions {
        backend,
        source_path: Some(py_path.to_path_buf()),
        ..AotOptions::default()
    };
    let rep = build_executable_from_bytes(tag, &src, &exe, opts)
        .unwrap_or_else(|e| panic!("AOT build ({backend:?}) failed for {tag}: {e}"));
    let out = Command::new(&rep.exe_path)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn assert_both_backends_match_cpython(tag: &str, src: &str) {
    let dir = fresh_dir(tag);
    let py_path = dir.join(format!("{tag}.py"));
    fs::write(&py_path, src).unwrap_or_else(|e| panic!("write {}: {e}", py_path.display()));

    let (cp_code, cp_out, cp_err) = run_cpython_file(&py_path, &dir);
    assert_eq!(
        cp_code, 0,
        "CPython 3.14 failed for {tag}:\nstdout:\n{cp_out}\nstderr:\n{cp_err}"
    );

    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        let (code, out, err) = run_aot_file(tag, &py_path, &dir, backend);
        assert_eq!(
            code, 0,
            "pyc ({backend:?}) exited {code} for {tag}:\nstdout:\n{out}\nstderr:\n{err}"
        );
        assert_eq!(
            out, cp_out,
            "stdout mismatch on {tag} ({backend:?})\n--- pyc ---\n{out}\n--- cpython ---\n{cp_out}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

fn emit_llvm_ir_for(module_name: &str, src: &str) -> String {
    let ir = frontend_to_ir(module_name, src.as_bytes(), AotOptions::default())
        .unwrap_or_else(|e| panic!("frontend_to_ir failed for {module_name}: {e}"));
    pyc_codegen_llvm::emit_llvm_ir_ex(&ir, module_name, "", &[], &LlvmStartupConfig::default())
}

fn extract_llvm_fn_block(ir_text: &str, py_fn_name: &str) -> String {
    let marker = format!("; pyc-fn: {py_fn_name}\n");
    let Some(start) = ir_text.find(&marker) else {
        panic!("did not find `{marker}` in emitted LLVM IR");
    };
    let rest = &ir_text[start..];
    let end = rest.find("\n}\n").map_or(rest.len(), |i| i + 3);
    rest[..end].to_owned()
}

fn measure_min_ms<F: FnMut() -> String>(mut f: F) -> (f64, String) {
    let mut best = f64::INFINITY;
    let mut out = String::new();
    for _ in 0..3 {
        let t0 = Instant::now();
        out = f();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if ms < best {
            best = ms;
        }
    }
    (best, out)
}

#[test]
fn grand_phase29_pic_4way_megamorphic_and_call_method_parity() {
    let src = r#"
# 1. 4-class polymorphic visitor hierarchy (exercises all 4 PIC ways + zero-BoundMethod CallMethod)
class AddNode:
    def __init__(self, a, b):
        self.a = a
        self.b = b
    def eval(self, k):
        return self.a + self.b + k
    def bump(self, d):
        self.a = self.a + d

class SubNode:
    def __init__(self, a, b):
        self.b = b
        self.a = a
        self.tag = 1
    def eval(self, k):
        return (self.a - self.b) + k
    def bump(self, d):
        self.b = self.b - d

class MulNode:
    def __init__(self, a, b):
        self.scale = 3
        self.a = a
        self.b = b
    def eval(self, k):
        return (self.a * self.b) + self.scale + k
    def bump(self, d):
        self.scale = self.scale + d

class XorNode:
    def __init__(self, a, b):
        self.a = a
        self.b = b
        self.bias = 7
    def eval(self, k):
        return (self.a ^ self.b) + self.bias + k
    def bump(self, d):
        self.bias = self.bias ^ d

def run_4way(nodes, rounds):
    acc = 0
    for r in range(rounds):
        for n in nodes:
            acc += n.eval(r)
            n.bump(1)
            acc += n.a
    return acc

nodes4 = [
    AddNode(10, 20),
    SubNode(50, 12),
    MulNode(3, 7),
    XorNode(19, 5),
]
print("4way:", run_4way(nodes4, 40))

# 2. 8-class megamorphic hierarchy (>4 classes: triggers PIC_MEGA + 4096-entry MEGA_IC_TABLE)
class M0:
    def __init__(self, v): self.x = v
    def step(self, d): return self.x + d
class M1:
    def __init__(self, v): self.p = 1; self.x = v
    def step(self, d): return self.x * 2 + d
class M2:
    def __init__(self, v): self.p = 1; self.q = 2; self.x = v
    def step(self, d): return self.x * 3 - d
class M3:
    def __init__(self, v): self.x = v; self.r = 9
    def step(self, d): return self.x + self.r + d
class M4:
    def __init__(self, v): self.x = v
    def step(self, d): return (self.x ^ d) + 4
class M5:
    def __init__(self, v): self.a = 2; self.x = v
    def step(self, d): return self.x - self.a + d * 2
class M6:
    def __init__(self, v): self.x = v; self.b = 5
    def step(self, d): return self.x + self.b * d
class M7:
    def __init__(self, v): self.c = 11; self.x = v
    def step(self, d): return self.c + self.x - d

def run_mega(objs):
    total = 0
    for r in range(25):
        for o in objs:
            total += o.step(r)
            o.x = o.x + 1
            total += o.x
    return total

mega_objs = [M0(1), M1(2), M2(3), M3(4), M4(5), M5(6), M6(7), M7(8)]
print("mega:", run_mega(mega_objs))

# 3. Runtime class method monkey-patching (TYPE_EPOCH invalidation) + instance shadowing
def eval_all(objs, k):
    s = 0
    for o in objs:
        s += o.eval(k)
    return s

p_nodes = [AddNode(2, 3), SubNode(10, 4), MulNode(2, 5), XorNode(6, 3)]
print("patch_before:", eval_all(p_nodes, 1))
AddNode.eval = lambda self, k: self.a * 100 + self.b * 10 + k
print("patch_after_cls:", eval_all(p_nodes, 1))
p_nodes[1].eval = lambda k: 9999 + k
print("patch_after_inst:", eval_all(p_nodes, 2))

# 4. Descriptors, staticmethod, classmethod, __getattr__, __setattr__, defaults/kwargs
class Special:
    factor = 5
    def __init__(self, v):
        self._v = v
    @property
    def val(self):
        return self._v * 2
    @val.setter
    def val(self, nv):
        self._v = nv + 1
    @staticmethod
    def sm(x, y=10):
        return x + y
    @classmethod
    def cm(cls, x):
        return cls.factor * x
    def kw(self, a, b=3, *rest):
        t = a + b
        for r in rest:
            t += r
        return t
    def __getattr__(self, name):
        if name == "dyn_call":
            return lambda z: self._v + z + 100
        return "missing:" + name

sp = Special(7)
sp.val = 20
print("special:", sp.val, sp.sm(4), sp.sm(4, 9), sp.cm(6), sp.kw(1), sp.kw(1, 2, 3, 4), sp.dyn_call(8), sp.unknown)

class DynSet:
    def __init__(self):
        object.__setattr__(self, "log", [])
    def __setattr__(self, name, value):
        self.log.append((name, value))
        object.__setattr__(self, name, value * 2)

ds = DynSet()
for i in range(4):
    ds.v = i + 1
print("dynset:", ds.v, ds.log)
"#;
    assert_both_backends_match_cpython("pic_4way_mega_call_method", src);
}

#[test]
fn grand_phase29_math_and_builtin_intrinsics_parity_and_ir() {
    let src = r#"
import math
from math import sin as m_sin, cos as m_cos, fabs as m_fabs, fma as m_fma

def fmt(x):
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return f"{x:.10f}"
    return repr(x)

def run_math_core(vals):
    out = []
    for x in vals:
        out.append(fmt(math.sin(x)))
        out.append(fmt(math.cos(x)))
        out.append(fmt(math.tan(x)))
        out.append(fmt(math.fabs(x)))
        out.append(math.floor(x))
        out.append(math.ceil(x))
        out.append(fmt(m_sin(x) + m_cos(x) + m_fabs(x)))
    for x in [0.1, 1.0, 2.5, 10.0]:
        out.append(fmt(math.exp(x)))
        out.append(fmt(math.log(x)))
        out.append(fmt(math.hypot(x, x + 1.5)))
        out.append(fmt(math.pow(x, 2.5)))
        out.append(fmt(math.fma(x, 1.25, -0.5)))
        out.append(fmt(m_fma(x, 2.0, 3.0)))
    return out

print("math_core:", run_math_core([-2.75, -0.5, 0.0, 0.5, 1.25, 3, -4]))

# Math edge cases: inf, nan, BigInt floor/ceil, domain & overflow errors
edges = [
    fmt(math.fabs(float("-inf"))),
    fmt(math.fabs(-0.0)),
    math.floor(1e20),
    math.ceil(-1e20),
    math.floor(42),
    math.ceil(-42),
    fmt(math.exp(-1000.0)),
    fmt(math.hypot(3.0, 4.0)),
    fmt(math.hypot(float("inf"), float("nan"))),
    fmt(math.pow(0.0, 0.0)),
    fmt(math.pow(-2.0, 3.0)),
    fmt(math.fma(0.0, 5.0, -0.0)),
]
print("math_edges:", edges)

def check_err(fn):
    try:
        fn()
        return "ok"
    except Exception as e:
        return type(e).__name__

print("math_errs:", [
    check_err(lambda: math.log(0.0)),
    check_err(lambda: math.log(-1.0)),
    check_err(lambda: math.sin(float("inf"))),
    check_err(lambda: math.cos(float("nan")) and None),
    check_err(lambda: math.pow(-2.0, 0.5)),
    check_err(lambda: math.pow(0.0, -1.0)),
    check_err(lambda: math.exp(1000.0)),
    check_err(lambda: math.pow(1e200, 2.0)),
    check_err(lambda: math.floor(float("inf"))),
    check_err(lambda: math.ceil(float("nan"))),
])

# Builtin intrinsics: abs, min, max, len, ord, chr, isinstance, list.append
class CustomNum:
    def __init__(self, v):
        self.v = v
    def __abs__(self):
        return self.v + 1000
    def __len__(self):
        return self.v
    def __lt__(self, other):
        return self.v < other.v

class MyInt(int):
    pass

class MyList(list):
    pass

class CustomAppender:
    def __init__(self):
        self.items = []
    def append(self, x):
        self.items.append(x * 10)
        return len(self.items)

def run_builtins():
    lim = -(1 << 47)
    big = -(1 << 100)
    a_res = [
        abs(0), abs(17), abs(-17), abs(lim), abs(big),
        fmt(abs(-3.5)), fmt(abs(float("-inf"))), abs(True), abs(False),
        abs(CustomNum(5)),
    ]
    nan = float("nan")
    mm_res = [
        min(3, 7), min(7, 3), max(3, 7), max(7, 3),
        min(-5, 2.5), max(-5, 2.5),
        type(min(1, 1.0)).__name__, type(min(1.0, 1)).__name__,
        type(max(1, 1.0)).__name__, type(max(1.0, 1)).__name__,
        fmt(min(nan, 1.0)), fmt(min(1.0, nan)),
        fmt(max(nan, 1.0)), fmt(max(1.0, nan)),
        min("beta", "alpha"), max("beta", "alpha"),
        min(CustomNum(4), CustomNum(9)).v, max(CustomNum(4), CustomNum(9)).v,
    ]
    l_res = [
        len([]), len([1, 2, 3]), len((4, 5)), len("hello"),
        len("cafe\u00e9\u4e2d\U00010348"), len(b"abcd"),
        len({"a": 1, "b": 2}), len({1, 2, 3, 4}), len(range(10, 30, 3)),
        len(CustomNum(77)), check_err(lambda: len(42)),
    ]
    oc_res = [
        ord("A"), ord("z"), ord("\u00e9"), ord("\u4e2d"), ord("\U00010348"),
        ord(b"Z"),
        chr(65), chr(97), chr(0x00e9), chr(0x4e2d), chr(0x10348),
        check_err(lambda: ord("")), check_err(lambda: ord("ab")),
        check_err(lambda: chr(-1)), check_err(lambda: chr(0x110000)),
    ]
    samples = [42, 3.14, True, "hi", [1], {"k": 1}, (1, 2), b"xy", MyInt(9), MyList([1]), CustomNum(1)]
    is_res = []
    for s in samples:
        is_res.append((
            isinstance(s, int),
            isinstance(s, float),
            isinstance(s, bool),
            isinstance(s, str),
            isinstance(s, list),
            isinstance(s, dict),
            isinstance(s, tuple),
            isinstance(s, bytes),
        ))
    # list.append: local MakeList, param list, and custom .append returning non-None
    local_xs = []
    for i in range(6):
        local_xs.append(i * 2)
    def push_into(target, n):
        rets = []
        for i in range(n):
            rets.append(target.append(i + 1))
        return rets
    param_xs = []
    r1 = push_into(param_xs, 4)
    ca = CustomAppender()
    r2 = push_into(ca, 3)
    return a_res, mm_res, l_res, oc_res, is_res, local_xs, param_xs, r1, ca.items, r2

res = run_builtins()
for idx, part in enumerate(res):
    print(f"builtins_{idx}:", part)

# Monkey-patching soundness for math.* and builtins
def hot_sin_len(x, xs):
    return math.sin(x), len(xs), abs(x)

print("patch_before:", fmt(hot_sin_len(-2.0, [1, 2, 3])[0]), hot_sin_len(-2.0, [1, 2, 3])[1:])
orig_sin = math.sin
math.sin = lambda v: v * 100.0
print("patch_math:", hot_sin_len(-2.0, [1, 2, 3]))
math.sin = orig_sin
print("patch_restored:", fmt(hot_sin_len(0.5, [1, 2])[0]))
"#;
    assert_both_backends_match_cpython("math_and_builtin_intrinsics", src);

    // Structural LLVM IR inspection: verify real hardware / LLVM intrinsics and Phase 29 fast helpers.
    let ir_probe = r#"
import math

class Box:
    def __init__(self, v):
        self.v = v
    def bump(self, k):
        return self.v + k

def kernel_all(x, y, z, xs, s, ch, obj):
    a = math.sin(x) + math.cos(x) + math.tan(x)
    b = math.exp(x) + math.log(y) + math.fabs(x)
    c = math.floor(x) + math.ceil(y)
    d = math.hypot(x, y) + math.pow(y, z) + math.fma(x, y, z)
    n = len(xs) + ord(s) + isinstance(x, float) + abs(c)
    xs.append(n)
    local_buf = []
    local_buf.append(n)
    t = chr(ch)
    m = obj.bump(n)
    return a + b + d, t, m, len(local_buf)
"#;
    let llvm_ir = emit_llvm_ir_for("p29_intrinsics_ir", ir_probe);
    let fn_ir = extract_llvm_fn_block(&llvm_ir, "kernel_all");
    for expected in [
        "@llvm.sin.f64",
        "@llvm.cos.f64",
        "@llvm.exp.f64",
        "@llvm.log.f64",
        "@llvm.floor.f64",
        "@llvm.ceil.f64",
        "@llvm.fabs.f64",
        "@llvm.pow.f64",
        "@llvm.fma.f64",
        "@pyc_rt_libm_tan",
        "@pyc_rt_libm_hypot",
        "@pyc_rt_fast_len",
        "@pyc_rt_fast_ord",
        "@pyc_rt_fast_chr",
        "@pyc_rt_isinstance_builtin",
        "@pyc_rt_list_append",
        "@pyc_rt_try_list_append",
        "@pyc_rt_call_method_ic",
    ] {
        assert!(
            fn_ir.contains(expected),
            "expected `{expected}` in LLVM IR of `kernel_all`, got:\n{fn_ir}"
        );
    }
}

#[test]
fn grand_phase29_escape_closures_and_generator_fusion_parity_and_ir() {
    let src = r#"
# 1. Non-escaping tuples (direct unpack + loop-carried swap)
def fib_tuple(n):
    a, b = (0, 1)
    for _ in range(n):
        a, b = (b, a + b)
    return a

print("fib_tuple:", fib_tuple(30))

# 2. Small non-escaping fixed-size list (SROA)
def fixed_buf(n):
    buf = [1, 2, 3, 4]
    acc = 0
    for i in range(n):
        buf[0] = buf[0] + 1
        buf[1] = buf[1] + buf[0]
        buf[2] = buf[2] ^ i
        buf[3] = buf[0] + buf[2]
        acc += buf[1] + buf[3]
    return acc

print("fixed_buf:", fixed_buf(50))

# 3. Non-escaping local closures (read-only capture + mutable nonlocal capture)
def closure_sum(n, scale):
    bias = 7
    def step(x):
        return x * scale + bias
    acc = 0
    for i in range(n):
        acc += step(i)
    return acc

def closure_nonlocal(n):
    total = 0
    def add_one(v):
        nonlocal total
        total += v * 2 + 1
        return total
    last = 0
    for i in range(n):
        last = add_one(i)
    return total, last

print("closures:", closure_sum(40, 3), closure_nonlocal(25))

# 4. Single-yield & multi-yield generators, filtered genexpr, chained sum(gen(n)), break/continue/exc
def squares(n):
    for i in range(n):
        yield i * i

def pairs(n):
    for i in range(n):
        yield i
        yield i * 10 + 1

def maybe_fail(n, boom):
    for i in range(n):
        if i == boom:
            raise ValueError("boom at " + str(i))
        yield i * 3

def run_gen_suite(n):
    s1 = sum(x + 1 for x in squares(n))
    s2 = sum(x * 2 + 1 for x in squares(n) if x % 3 != 0)
    s3 = 0
    for v in pairs(n):
        if v % 4 == 0:
            continue
        s3 += v
        if s3 > 500:
            break
    s4 = sum(x for x in squares(0))
    s5 = 0
    for x in (k * k - 1 for k in range(n) if k % 2 == 1):
        s5 += x
    return s1, s2, s3, s4, s5

print("gens:", run_gen_suite(30))

# Exception inside fused generator body & consumer loop
def test_gen_exc():
    acc = 0
    try:
        for v in maybe_fail(10, 4):
            acc += v
    except ValueError as e:
        return acc, str(e)
    return acc, "none"

print("gen_exc:", test_gen_exc())

# Mid-run monkey-patching of generator factory & sum
def run_chained(n):
    return sum(x + 1 for x in squares(n))

print("chained_before:", run_chained(10))
orig_squares = squares
def squares(n):
    for i in range(n):
        yield i + 100
print("chained_patched_gen:", run_chained(10))
squares = orig_squares
orig_sum = sum
def sum(it):
    out = 10000
    for v in it:
        out += v
    return out
print("chained_patched_sum:", run_chained(10))
sum = orig_sum
print("chained_restored:", run_chained(10))
"#;
    assert_both_backends_match_cpython("escape_closures_gen_fusion", src);

    // Structural LLVM IR assertions for escape elimination and generator fusion.
    let ir_probe = r#"
def squares(n):
    for i in range(n):
        yield i * i

def fib_tuple(n):
    a, b = (0, 1)
    for _ in range(n):
        a, b = (b, a + b)
    return a

def fixed_buf(n):
    buf = [1, 2, 3, 4]
    acc = 0
    for i in range(n):
        buf[0] = i + 1
        buf[1] = buf[0] + 2
        acc += buf[0] + buf[1] + buf[2] + buf[3]
    return acc

def closure_sum(n, scale):
    bias = 7
    def step(x):
        return x * scale + bias
    acc = 0
    for i in range(n):
        acc += step(i)
    return acc

def run_inline_gen(n):
    acc = 0
    for x in (i * i + 1 for i in range(n)):
        acc += x
    return acc

def run_chained_sum(n):
    return sum(x + 1 for x in squares(n))
"#;
    let llvm_ir = emit_llvm_ir_for("p29_escape_ir", ir_probe);

    let fib_ir = extract_llvm_fn_block(&llvm_ir, "fib_tuple");
    assert!(
        !fib_ir.contains("@pyc_rt_make_tuple"),
        "expected ZERO @pyc_rt_make_tuple in fib_tuple, got:\n{fib_ir}"
    );

    let buf_ir = extract_llvm_fn_block(&llvm_ir, "fixed_buf");
    assert!(
        !buf_ir.contains("@pyc_rt_make_list"),
        "expected ZERO @pyc_rt_make_list in fixed_buf, got:\n{buf_ir}"
    );

    let clos_ir = extract_llvm_fn_block(&llvm_ir, "closure_sum");
    assert!(
        !clos_ir.contains("@pyc_rt_make_func"),
        "expected ZERO @pyc_rt_make_func in closure_sum, got:\n{clos_ir}"
    );

    let inline_gen_ir = extract_llvm_fn_block(&llvm_ir, "run_inline_gen");
    assert!(
        !inline_gen_ir.contains("@pyc_rt_make_generator"),
        "expected ZERO @pyc_rt_make_generator in run_inline_gen, got:\n{inline_gen_ir}"
    );

    let chained_ir = extract_llvm_fn_block(&llvm_ir, "run_chained_sum");
    let gen_calls = chained_ir.matches("@pyc_rt_make_generator").count();
    assert!(
        gen_calls <= 1 && chained_ir.contains("@pyc_rt_global_fn_epoch"),
        "expected chained sum(gen) to fuse both generators on the epoch-guarded fast path (at most 1 cold fallback make_generator), found {gen_calls}:\n{chained_ir}"
    );
}

#[test]
fn grand_phase29_performance_gates_llvm_o3() {
    let dir = fresh_dir("perf_gates");
    let is_release = !cfg!(debug_assertions);

    // 1. 4-class polymorphic visitor dispatch (400,000 virtual method calls)
    let visitor_src = r#"
class AddOp:
    def __init__(self, a, b):
        self.a = a
        self.b = b
    def eval(self, k):
        return self.a + self.b + k

class SubOp:
    def __init__(self, a, b):
        self.b = b
        self.a = a
        self.pad = 1
    def eval(self, k):
        return self.a - self.b + k

class MulOp:
    def __init__(self, a, b):
        self.scale = 3
        self.a = a
        self.b = b
    def eval(self, k):
        return self.a * self.b + self.scale + k

class XorOp:
    def __init__(self, a, b):
        self.a = a
        self.b = b
        self.bias = 7
    def eval(self, k):
        return (self.a ^ self.b) + self.bias + k

def bench_visitor():
    nodes = [
        AddOp(11, 23),
        SubOp(97, 31),
        MulOp(7, 13),
        XorOp(41, 19),
    ]
    acc = 0
    for r in range(100000):
        for n in nodes:
            acc += n.eval(r)
    return acc

print(bench_visitor())
"#;

    // 2. Chained generator pipeline sum(x + 1 for x in squares(300000))
    let gen_src = r#"
def squares(n):
    for i in range(n):
        yield i * i

def bench_gen():
    total = 0
    for _ in range(3):
        total += sum(x + 1 for x in squares(300000))
    return total

print(bench_gen())
"#;

    // 3. Math + builtin intrinsics loop
    let math_src = r#"
import math

def bench_math():
    acc = 0.0
    for i in range(1, 200001):
        x = i * 0.0001
        s = math.sin(x)
        c = math.cos(x)
        v = math.fma(s, c, math.fabs(s - c))
        acc += min(max(v, -1.0), 2.0) + abs(-0.25)
    return f"{acc:.6f}"

print(bench_math())
"#;

    let cases: [(&str, &str, f64); 3] = [
        ("visitor_4way", visitor_src, 5.0),
        ("gen_pipeline", gen_src, 10.0),
        ("math_builtins", math_src, 5.0),
    ];

    for (name, src, min_speedup) in cases {
        let py_path = dir.join(format!("{name}.py"));
        fs::write(&py_path, src).unwrap_or_else(|e| panic!("write {}: {e}", py_path.display()));

        let exe_path = dir.join(format!("{name}_llvm"));
        let opts = AotOptions {
            backend: CodegenBackend::Llvm,
            source_path: Some(py_path.clone()),
            ..AotOptions::default()
        };
        let rep = build_executable_from_bytes(name, src.as_bytes(), &exe_path, opts)
            .unwrap_or_else(|e| panic!("LLVM build failed for {name}: {e}"));

        let (cp_ms, cp_out) = measure_min_ms(|| {
            let (code, out, err) = run_cpython_file(&py_path, &dir);
            assert_eq!(code, 0, "CPython {name} failed: {err}");
            out
        });
        let (pyc_ms, pyc_out) = measure_min_ms(|| {
            let out = Command::new(&rep.exe_path)
                .current_dir(&dir)
                .output()
                .unwrap_or_else(|e| panic!("run {} failed: {e}", rep.exe_path.display()));
            assert_eq!(
                out.status.code().unwrap_or(-1),
                0,
                "pyc LLVM {name} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).into_owned()
        });

        assert_eq!(pyc_out, cp_out, "stdout mismatch on {name}");
        let speedup = cp_ms / pyc_ms;
        eprintln!(
            "[Phase 29 Perf] {name}: pyc LLVM = {pyc_ms:.2} ms, CPython 3.14 = {cp_ms:.2} ms, speedup = {speedup:.2}x (target >= {min_speedup:.1}x, release={is_release})"
        );
        if is_release {
            assert!(
                speedup >= min_speedup,
                "{name} speedup {speedup:.2}x below Phase 29 target {min_speedup:.1}x (pyc={pyc_ms:.2}ms, cpython={cp_ms:.2}ms)"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
