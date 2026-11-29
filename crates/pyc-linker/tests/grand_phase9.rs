//! Phase 9 Grand Verification Suite:
//! 1. Multi-module AOT package compilation (relative imports, circular imports, `__all__`, `__file__`, incremental `.pyc_cache/`).
//! 2. Embedded Cranelift JIT (`eval()`, `exec()`, `compile()`, runtime `.py` import, real Python 3.14 stdlib `.py` import).
//! 3. Core `pyc-stdlib` (`open`/`io`, `os`/`pathlib`, `json`, `re`, `struct`, `base64`, `zlib`, `hashlib`, `collections`, `itertools`, `functools`, `bisect`, `heapq`, `fractions`, `csv`, `dataclasses`).
//! 4. Native OS/FFI stdlib (`socket` TCP loopback, `subprocess.run`, `ctypes` via `libffi.so.8` calling `libm.so.6` and `libc.so.6`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, build_executable_from_bytes};
use pyc_linker::{LinkOptions, build_project_executable};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase9_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython_file(path: &std::path::Path) -> String {
    let out = Command::new("/usr/bin/python3.14")
        .arg(path)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    assert!(
        out.status.success(),
        "CPython 3.14 failed on {}:\nstderr:\n{}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn run_cpython_code(src: &str) -> String {
    let out = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(src)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    assert!(
        out.status.success(),
        "CPython 3.14 failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn run_aot_single(tag: &str, src: &str) -> String {
    let dir = fresh_dir(tag);
    let exe = dir.join("prog");
    let res = build_executable_from_bytes(tag, src.as_bytes(), &exe, AotOptions::default());
    let report = res.unwrap_or_else(|e| panic!("AOT build failed for {tag}: {e}"));
    let out = Command::new(&report.exe_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to execute {}: {e}", report.exe_path.display()));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "compiled binary {tag} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    stdout
}

#[test]
fn phase9_multi_module_package_relative_circular_all_and_cache() {
    let root = fresh_dir("multimod");
    let pkg = root.join("pkg");
    let sub = pkg.join("sub");
    fs::create_dir_all(&sub).unwrap_or_else(|e| panic!("mkdir: {e}"));

    fs::write(
        pkg.join("__init__.py"),
        r#"
__all__ = ["VERSION", "make_adder"]
VERSION = "9.0"
_SECRET = "hidden"
from .core import make_adder
"#,
    )
    .unwrap_or_else(|e| panic!("write: {e}"));

    fs::write(
        pkg.join("core.py"),
        r#"
from . import helpers

SCALE = 10

def make_adder(k):
    def add(x):
        return x + k + SCALE
    return add

def gen_scaled(n):
    for i in range(n):
        yield i * SCALE

def run_callback(cb, v):
    return cb(v)

def use_helper(n):
    return helpers.double(n) + SCALE
"#,
    )
    .unwrap_or_else(|e| panic!("write: {e}"));

    // Circular import: `helpers` imports `core` (already cached in `sys.modules`!).
    fs::write(
        pkg.join("helpers.py"),
        r#"
from . import core

def double(x):
    return x * 2

def read_core_scale():
    return core.SCALE
"#,
    )
    .unwrap_or_else(|e| panic!("write: {e}"));

    fs::write(sub.join("__init__.py"), "SUB_TAG = 'subpkg'\n")
        .unwrap_or_else(|e| panic!("write: {e}"));

    fs::write(
        sub.join("leaf.py"),
        r#"
from ..helpers import double
from .. import VERSION

def describe(n):
    return f"{VERSION}:{double(n)}"
"#,
    )
    .unwrap_or_else(|e| panic!("write: {e}"));

    let main_py = root.join("main.py");
    fs::write(
        &main_py,
        r#"
import pkg.sub.leaf
from pkg import *
from pkg.core import gen_scaled, run_callback, use_helper
from pkg.helpers import read_core_scale

MAIN_BIAS = 1000

def main_cb(v):
    return v + MAIN_BIAS

print("dotted:", pkg.sub.SUB_TAG, pkg.sub.leaf.describe(21))
print("star:", VERSION, make_adder(5)(7))
try:
    _ = _SECRET
    print("secret_leaked")
except NameError:
    print("secret_hidden")
print("gen:", list(gen_scaled(4)))
print("circular:", use_helper(6), read_core_scale())
print("cb_globals:", run_callback(main_cb, 42))
print("pkg_meta:", pkg.__name__, pkg.__package__, pkg.sub.leaf.__package__)
print("has_file:", __file__.endswith("main.py"), pkg.core.__file__.endswith("core.py"))
"#,
    )
    .unwrap_or_else(|e| panic!("write: {e}"));

    let expected = run_cpython_file(&main_py);

    // Build 1: cold cache!
    let exe1 = root.join("app1");
    let opts = LinkOptions::default();
    let rep1 = build_project_executable(&main_py, &exe1, &opts)
        .unwrap_or_else(|e| panic!("multi-module build 1 failed: {e}"));
    assert_eq!(rep1.cache_hits, 0, "cold build should have 0 cache hits");
    assert!(
        rep1.sub_modules.len() >= 5,
        "expected >= 5 sub-modules, got {:?}",
        rep1.sub_modules
    );

    let out1 = Command::new(&exe1)
        .output()
        .unwrap_or_else(|e| panic!("run app1: {e}"));
    let stdout1 = String::from_utf8_lossy(&out1.stdout).into_owned();
    let stderr1 = String::from_utf8_lossy(&out1.stderr).into_owned();
    assert!(
        out1.status.success(),
        "app1 failed:\nstdout:\n{stdout1}\nstderr:\n{stderr1}"
    );
    assert_eq!(
        stdout1, expected,
        "multi-module AOT mismatch vs CPython 3.14"
    );

    // Build 2: warm incremental `.pyc_cache/`!
    let exe2 = root.join("app2");
    let rep2 = build_project_executable(&main_py, &exe2, &opts)
        .unwrap_or_else(|e| panic!("multi-module build 2 failed: {e}"));
    assert_eq!(
        rep2.cache_hits,
        rep2.sub_modules.len(),
        "warm build should hit cache for all {} sub-modules (got {})",
        rep2.sub_modules.len(),
        rep2.cache_hits
    );

    let out2 = Command::new(&exe2)
        .output()
        .unwrap_or_else(|e| panic!("run app2: {e}"));
    assert!(out2.status.success());
    assert_eq!(String::from_utf8_lossy(&out2.stdout), expected);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn phase9_embedded_cranelift_jit_eval_exec_compile_and_dynamic_import() {
    let src = r#"
import os, sys, tempfile

# 1. eval() with expressions, comprehensions, and custom globals/locals
print("eval1:", eval("2 + 3 * 4"))
print("eval2:", eval("x * y + z", {"x": 6, "y": 7}, {"z": 100}))
print("eval3:", eval("[i * i for i in range(6)]"))

# 2. exec() defining functions & classes invoked from AOT code
ns = {}
exec("""
def poly(x):
    return x * x + 2 * x + 1

class Box:
    def __init__(self, v):
        self.v = v
    def scaled(self, k):
        return self.v * k

ans = poly(9)
""", ns)
print("exec1:", ns["ans"], ns["poly"](11), ns["Box"](7).scaled(6))

# 3. compile() + eval() / exec()
c_expr = compile("a * 10 + b", "<expr>", "eval")
print("compile_eval:", eval(c_expr, {"a": 4, "b": 2}))
c_stmt = compile("total = sum(range(1, 11))", "<exec>", "exec")
ns2 = {}
exec(c_stmt, ns2)
print("compile_exec:", ns2["total"])

# 4. Runtime dynamic `.py` file generated AFTER AOT compilation and imported via Cranelift JIT!
with tempfile.TemporaryDirectory() as td:
    dyn_path = os.path.join(td, "dyn_runtime_mod.py")
    with open(dyn_path, "w") as f:
        f.write("MAGIC = 1234\ndef compute(n):\n    return MAGIC + n * n\n")
    sys.path.insert(0, td)
    m = __import__("dyn_runtime_mod")
    print("jit_import:", m.MAGIC, m.compute(10))

# 5. Real pure-Python CPython 3.14 stdlib `.py` module imported & JIT-compiled!
import colorsys
r, g, b = colorsys.hsv_to_rgb(0.0, 1.0, 1.0)
print("colorsys:", round(r, 2), round(g, 2), round(b, 2))
"#;

    let expected = run_cpython_code(src);
    let actual = run_aot_single("jit_eval_exec", src);
    assert_eq!(
        actual, expected,
        "JIT eval/exec/import mismatch vs CPython 3.14"
    );
}

#[test]
fn phase9_core_stdlib_io_os_json_re_struct_zlib_hashlib_collections_itertools_functools() {
    let src = r#"
import io, os, pathlib, tempfile, json, re, struct, base64, zlib, hashlib
import collections, itertools, functools, bisect, heapq, fractions, csv, dataclasses, operator

# 1. open(), io.StringIO, io.BytesIO, os, pathlib, tempfile
with tempfile.TemporaryDirectory() as td:
    p = pathlib.Path(td) / "sub" / "hello.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("line1\nline2\nline3\n")
    with open(str(p), "r") as f:
        lines = [ln.strip() for ln in f]
    print("io_lines:", lines, p.name, p.stem, p.suffix, os.path.isfile(str(p)))

sio = io.StringIO("alpha\nbeta\n")
print("sio:", sio.readline().strip(), sio.read().strip())
bio = io.BytesIO()
bio.write(b"abc")
bio.seek(0)
print("bio:", bio.read(), bio.getvalue())

# 2. json, struct, base64, zlib, hashlib
obj = {"b": [1, True, None, 2.5], "a": "hello\nworld"}
dumped = json.dumps(obj, sort_keys=True)
print("json:", dumped, json.loads(dumped)["b"])

packed = struct.pack(">HIh", 0x1234, 0x01020304, -5)
print("struct:", struct.calcsize(">HIh"), struct.unpack(">HIh", packed))

b64 = base64.b64encode(b"pyc-compiler")
print("b64:", b64, base64.b64decode(b64))

raw = b"hello world " * 40
comp = zlib.compress(raw)
print("zlib:", len(comp) < len(raw), zlib.decompress(comp) == raw, zlib.crc32(b"123456789"))

print("sha256:", hashlib.sha256(b"abc").hexdigest())
print("sha1:", hashlib.sha1(b"abc").hexdigest())
print("md5:", hashlib.md5(b"abc").hexdigest())

# 3. re
m = re.search(r"(?P<user>[a-z]+)@(?P<host>[a-z]+\.[a-z]+)", "Contact: Alice@Example.Org!", re.IGNORECASE)
print("re_match:", m.group(0), m.group("user"), m.group("host"), m.span())
print("re_findall:", re.findall(r"\d+", "a1b22c333"))
print("re_sub:", re.sub(r"(\w+)=(\d+)", r"\1:[\2]", "x=10, y=20"))

# 4. collections
dq = collections.deque([1, 2, 3], maxlen=3)
dq.append(4)
dq.rotate(1)
print("deque:", list(dq))
cnt = collections.Counter("abracadabra")
print("counter:", cnt.most_common(2), cnt.total())
dd = collections.defaultdict(list)
dd["k"].append(99)
print("defaultdict:", dd["k"], len(dd["empty"]))
od = collections.OrderedDict([("a", 1), ("b", 2), ("c", 3)])
od.move_to_end("a")
print("od:", list(od.keys()))
Point = collections.namedtuple("Point", "x y")
pt = Point(3, 4)
print("nt:", pt.x, pt.y, pt[0], repr(pt))

# 5. itertools, functools, operator, bisect, heapq
print("islice:", list(itertools.islice(itertools.count(10, 3), 5)))
print("chain:", list(itertools.chain([1, 2], [3, 4])))
print("acc:", list(itertools.accumulate([1, 2, 3, 4])))
print("comb:", list(itertools.combinations([1, 2, 3], 2)))
print("prod:", list(itertools.product([1, 2], ["a", "b"])))
print("reduce:", functools.reduce(operator.mul, [1, 2, 3, 4, 5]))
add10 = functools.partial(operator.add, 10)
print("partial:", add10(32))

calls = 0
@functools.lru_cache(maxsize=32)
def fib(n):
    global calls
    calls += 1
    return n if n < 2 else fib(n - 1) + fib(n - 2)
print("lru:", fib(20), calls)

arr = [10, 20, 30, 40]
bisect.insort(arr, 25)
print("bisect:", bisect.bisect_left(arr, 25), arr)

h = [5, 1, 8, 3, 2]
heapq.heapify(h)
heapq.heappush(h, 0)
print("heapq:", [heapq.heappop(h) for _ in range(len(h))])

# 6. fractions, csv, dataclasses
f1 = fractions.Fraction(1, 3) + fractions.Fraction(1, 6)
print("frac:", str(f1), f1.numerator, f1.denominator)

rows = list(csv.reader(['a,b,"c,d"', '1,2,3']))
print("csv:", rows)

@dataclasses.dataclass
class Vec:
    x: int
    y: int = 10
v = Vec(5)
print("dc:", v.x, v.y, repr(v))
"#;

    let expected = run_cpython_code(src);
    let actual = run_aot_single("core_stdlib", src);
    assert_eq!(actual, expected, "core stdlib mismatch vs CPython 3.14");
}

#[test]
fn phase9_socket_loopback_subprocess_and_ctypes_libffi() {
    let src = r#"
import socket, threading, subprocess, ctypes

# 1. Real TCP loopback server/client across OS threads
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 0))
port = srv.getsockname()[1]
srv.listen(1)

received = []
def server_worker():
    conn, _ = srv.accept()
    data = conn.recv(1024)
    received.append(data)
    conn.sendall(b"echo:" + data)
    conn.close()
    srv.close()

t = threading.Thread(target=server_worker)
t.start()

cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
cli.connect(("127.0.0.1", port))
cli.sendall(b"ping_pyc")
reply = cli.recv(1024)
cli.close()
t.join()
print("socket:", received[0], reply)

# 2. subprocess.run
cp = subprocess.run(["/bin/echo", "hello_subproc"], capture_output=True, text=True)
print("subproc:", cp.returncode, cp.stdout.strip())

# 3. ctypes via libffi.so.8 calling real native C libraries (`libm.so.6` & `libc.so.6`)
libm = ctypes.CDLL("libm.so.6")
libm.cos.argtypes = [ctypes.c_double]
libm.cos.restype = ctypes.c_double
libm.pow.argtypes = [ctypes.c_double, ctypes.c_double]
libm.pow.restype = ctypes.c_double
libm.hypot.argtypes = [ctypes.c_double, ctypes.c_double]
libm.hypot.restype = ctypes.c_double

libc = ctypes.CDLL("libc.so.6")
libc.strlen.argtypes = [ctypes.c_char_p]
libc.strlen.restype = ctypes.c_size_t

print("ctypes_libm:", round(libm.cos(0.0), 4), round(libm.pow(2.0, 10.0), 1), round(libm.hypot(3.0, 4.0), 1))
print("ctypes_libc:", libc.strlen(b"antigravity"), ctypes.sizeof(ctypes.c_double))
"#;

    let expected = run_cpython_code(src);
    let actual = run_aot_single("net_subproc_ctypes", src);
    assert_eq!(
        actual, expected,
        "socket/subprocess/ctypes mismatch vs CPython 3.14"
    );
}
