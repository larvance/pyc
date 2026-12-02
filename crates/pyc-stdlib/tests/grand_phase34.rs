//! Phase 34 Grand Verification Suite — Concurrency, Testing/Mocking, Full `ctypes`,
//! and Runtime Type/Introspection Standard Library Modules.
//!
//! Verifies byte-for-byte CPython 3.14 parity on BOTH Cranelift and LLVM `-O3` for:
//! - `concurrent.futures` (`ThreadPoolExecutor`, `ProcessPoolExecutor`, `Future`, `as_completed`, `wait`)
//! - `multiprocessing` (`Process`, `Pipe`, `Queue`, `Pool`, `Value`, `Array`, `shared_memory.SharedMemory`)
//! - `unittest` (`TestCase`, `TestSuite`, `TestLoader.discover`, `TextTestRunner`, decorators, `subTest`, `assertLogs`)
//!   and `unittest.mock` (`Mock`, `MagicMock`, `patch`, `patch.object`, `patch.dict`, `call`, `ANY`)
//! - `ctypes` (`Structure`, `Union`, `_pack_`, bitfields, nested arrays, `POINTER`/`cast`/`byref`/`memmove`/`memset`,
//!   real `libffi` `CFUNCTYPE` callback into `libc::qsort`, variadic `snprintf`)
//! - `abc`, `typing` (`Generic`, `Protocol` + `@runtime_checkable`, `TypedDict`, `NamedTuple`, PEP 604 `|`),
//!   `inspect` (`signature`, `bind`, `apply_defaults`), `dataclasses(frozen=True, order=True, slots=True)`,
//!   and `enum` (`Enum`, `IntEnum`, `StrEnum`, `Flag`, `IntFlag`, `auto`, `unique`)

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, CodegenBackend, build_executable_from_bytes};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase34_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython_file(script: &Path, cwd: &Path) -> String {
    let out = Command::new("/usr/bin/python3.14")
        .arg(script)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run /usr/bin/python3.14: {e}"));
    assert!(
        out.status.success(),
        "CPython 3.14 failed (code {:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn run_aot(tag: &str, src: &str, cwd: &Path, backend: CodegenBackend) -> String {
    let suffix = match backend {
        CodegenBackend::Cranelift => "clif",
        CodegenBackend::Llvm => "llvm",
    };
    let exe = cwd.join(format!("prog_{tag}_{suffix}"));
    let opts = AotOptions {
        backend,
        optimize: true,
        optimize_level: 3,
        ..AotOptions::default()
    };
    let rep = build_executable_from_bytes(tag, src.as_bytes(), &exe, opts)
        .unwrap_or_else(|e| panic!("AOT ({suffix}) build failed for {tag}: {e}"));
    let out = Command::new(&rep.exe_path)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "compiled binary ({suffix}) {tag} failed (code {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    stdout
}

fn assert_dual_backend_parity(tag: &str, src: &str, cwd: &Path) {
    let script_path = cwd.join(format!("{tag}.py"));
    let _ = fs::write(&script_path, src);
    let py_out = run_cpython_file(&script_path, cwd);
    let clif_out = run_aot(tag, src, cwd, CodegenBackend::Cranelift);
    assert_eq!(
        clif_out, py_out,
        "[{tag}] Cranelift stdout mismatch vs CPython 3.14!\n--- pyc (clif) ---\n{clif_out}\n--- python3.14 ---\n{py_out}"
    );
    let llvm_out = run_aot(tag, src, cwd, CodegenBackend::Llvm);
    assert_eq!(
        llvm_out, py_out,
        "[{tag}] LLVM -O3 stdout mismatch vs CPython 3.14!\n--- pyc (llvm) ---\n{llvm_out}\n--- python3.14 ---\n{py_out}"
    );
}

#[test]
fn phase34_concurrent_futures_and_multiprocessing_parity() {
    let dir = fresh_dir("mp_fut");
    let src = r#"
import os
import concurrent.futures as cf
import multiprocessing as mp
from multiprocessing import shared_memory

def sq(x):
    return x * x

def add_pair(a, b):
    return a + b

def worker_pid(_x):
    return os.getpid()

def boom(x):
    if x < 0:
        raise ValueError("negative")
    return x * 2

def pipe_worker(conn, val, arr, shm_name):
    msg = conn.recv()
    val.value = msg["n"] * 10
    for i in range(len(arr)):
        arr[i] = arr[i] + 100
    shm = shared_memory.SharedMemory(name=shm_name)
    shm.buf[0:5] = b"HELLO"
    shm.close()
    conn.send({"reply": msg["n"] + 1, "child_diff": os.getpid() != msg["ppid"]})
    conn.close()

def queue_worker(q, x):
    q.put((x, x * x * x))

if __name__ == "__main__":
    # 1. ProcessPoolExecutor + multiprocessing BEFORE any threads exist (fork-safe!)
    parent_pid = os.getpid()
    ctx = mp.get_context("fork")

    with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pex:
        mapped = list(pex.map(sq, [1, 2, 3, 4, 5]))
        print("proc_map:", mapped)
        pids = list(pex.map(worker_pid, [1, 2, 3, 4]))
        print("proc_distinct_pids:", all(p != parent_pid for p in pids))
        f_err = pex.submit(boom, -5)
        try:
            f_err.result()
            print("proc_err: missed")
        except ValueError as e:
            print("proc_err:", str(e))

    # 2. multiprocessing Process + Pipe + Value + Array + SharedMemory
    p_conn, c_conn = ctx.Pipe()
    sh_val = ctx.Value("i", 0)
    sh_arr = ctx.Array("i", [1, 2, 3, 4])
    shm = shared_memory.SharedMemory(create=True, size=16)
    proc = ctx.Process(target=pipe_worker, args=(c_conn, sh_val, sh_arr, shm.name))
    proc.start()
    p_conn.send({"n": 7, "ppid": parent_pid})
    reply = p_conn.recv()
    proc.join()
    got_shm = bytes(shm.buf[0:5])
    shm.close()
    shm.unlink()
    p_conn.close()
    c_conn.close()
    print("mp_pipe_val_arr_shm:", reply["reply"], reply["child_diff"], proc.exitcode, sh_val.value, list(sh_arr), got_shm)

    # 3. multiprocessing Queue & Pool.starmap
    q = ctx.Queue()
    qp = ctx.Process(target=queue_worker, args=(q, 4))
    qp.start()
    q_item = q.get()
    qp.join()
    print("mp_queue:", q_item)

    with ctx.Pool(2) as pool:
        print("mp_starmap:", pool.starmap(add_pair, [(1, 2), (3, 4), (5, 6)]))

    # 4. ThreadPoolExecutor + Future callbacks + as_completed + wait
    cb_seen = []
    with cf.ThreadPoolExecutor(max_workers=4) as tex:
        t_mapped = list(tex.map(sq, [2, 4, 6, 8]))
        print("thread_map:", t_mapped)
        futs = [tex.submit(sq, i) for i in range(6)]
        futs[0].add_done_callback(lambda f: cb_seen.append(f.result()))
        done_vals = sorted([f.result() for f in cf.as_completed(futs)])
        print("thread_as_completed:", done_vals)
        done_s, not_done_s = cf.wait(futs, return_when=cf.ALL_COMPLETED)
        print("thread_wait:", len(done_s), len(not_done_s), cb_seen)
"#;
    assert_dual_backend_parity("mp_fut", src, &dir);
}

#[test]
fn phase34_unittest_discovery_and_mock_parity() {
    let dir = fresh_dir("ut_mock");
    let pkg_dir = dir.join("suite_pkg");
    let _ = fs::create_dir_all(&pkg_dir);

    let test_file_1 = r#"
import unittest
import logging

class TestArithmetic(unittest.TestCase):
    log = []

    @classmethod
    def setUpClass(cls):
        cls.log.append("setup_cls")

    @classmethod
    def tearDownClass(cls):
        cls.log.append("teardown_cls")

    def setUp(self):
        self.base = 10
        self.addCleanup(lambda: self.log.append("cleanup"))

    def test_add_subtest(self):
        for i in range(3):
            with self.subTest(i=i):
                self.assertEqual(self.base + i, 10 + i)
        self.assertGreater(self.base, 5)
        self.assertLessEqual(self.base, 10)
        self.assertRegex("hello123", r"[a-z]+\d+")

    def test_raises_and_logs(self):
        with self.assertRaisesRegex(ValueError, "bad"):
            raise ValueError("very bad input")
        lg = logging.getLogger("ut.sample")
        with self.assertLogs("ut.sample", level="INFO") as cm:
            lg.info("running check")
        self.assertTrue(len(cm.output) >= 1)

    @unittest.skip("not ready")
    def test_skipped(self):
        self.fail("must not run")

    @unittest.expectedFailure
    def test_expected_fail(self):
        self.assertEqual(1, 2)
"#;

    let test_file_2 = r#"
import unittest
from unittest.mock import Mock, MagicMock, patch, call, ANY

class Service:
    def fetch(self, key):
        return "real:" + key

class TestMocking(unittest.TestCase):
    def test_mock_side_effect_and_calls(self):
        m = Mock(side_effect=[10, 20, KeyError("missing")])
        self.assertEqual(m("a"), 10)
        self.assertEqual(m("b", flag=True), 20)
        with self.assertRaises(KeyError):
            m("c")
        self.assertEqual(m.call_count, 3)
        m.assert_any_call("b", flag=ANY)
        m.assert_has_calls([call("a"), call("b", flag=True)])

    def test_magic_mock_and_patch_object(self):
        svc = Service()
        with patch.object(svc, "fetch", return_value="mocked") as pf:
            self.assertEqual(svc.fetch("k1"), "mocked")
            pf.assert_called_once_with("k1")
        self.assertEqual(svc.fetch("k1"), "real:k1")

        d = {"a": 1, "b": 2}
        with patch.dict(d, {"a": 99, "c": 3}):
            self.assertEqual(d["a"], 99)
            self.assertEqual(d["c"], 3)
        self.assertEqual(d, {"a": 1, "b": 2})

        mm = MagicMock()
        mm.api.get.return_value = {"ok": True}
        self.assertEqual(mm.api.get("/v1"), {"ok": True})
"#;

    let _ = fs::write(pkg_dir.join("test_a_math.py"), test_file_1);
    let _ = fs::write(pkg_dir.join("test_b_mock.py"), test_file_2);

    let driver = r#"
import io
import unittest

loader = unittest.TestLoader()
suite = loader.discover("suite_pkg", pattern="test_*.py")
buf = io.StringIO()
runner = unittest.TextTestRunner(stream=buf, verbosity=0)
res = runner.run(suite)
if res.errors:
    print("ERRORS:", res.errors)
if res.failures:
    print("FAILURES:", res.failures)
print("run_summary:", res.testsRun, res.wasSuccessful(), len(res.failures), len(res.errors), len(res.skipped), len(res.expectedFailures))
"#;
    assert_dual_backend_parity("ut_mock", driver, &dir);
}

#[test]
fn phase34_ctypes_structs_bitfields_arrays_and_qsort_callback_parity() {
    let dir = fresh_dir("ctypes_full");
    let src = r#"
import ctypes
from ctypes import (
    CDLL, Structure, Union, POINTER, CFUNCTYPE,
    c_int, c_uint32, c_int32, c_ubyte, c_char, c_double, c_size_t, c_char_p, c_void_p,
    sizeof, alignment, addressof, byref, pointer, cast, memmove, memset, string_at,
    create_string_buffer,
)

# 1. Normal vs packed Structure alignment and nested Struct + Array
class Padded(Structure):
    _fields_ = [("tag", c_ubyte), ("val", c_int32), ("d", c_double)]

class Packed(Structure):
    _pack_ = 1
    _fields_ = [("tag", c_ubyte), ("val", c_int32), ("d", c_double)]

print("sizes:", sizeof(Padded), alignment(Padded), sizeof(Packed), alignment(Packed))

p = Packed(7, -42, 3.25)
print("packed_vals:", p.tag, p.val, p.d)
p.val = 99
print("packed_mut:", p.val)

# 2. C bitfields (unsigned + signed)
class Flags(Structure):
    _fields_ = [
        ("a", c_uint32, 3),
        ("b", c_uint32, 5),
        ("c", c_int32, 4),
    ]

fl = Flags(5, 19, -3)
print("bitfields:", sizeof(Flags), fl.a, fl.b, fl.c)

# 3. Union overlapping uint32 and ubyte[4]
class WordBytes(Union):
    _fields_ = [("u32", c_uint32), ("bytes", c_ubyte * 4)]

wb = WordBytes()
wb.u32 = 0x11223344
print("union:", sizeof(WordBytes), hex(wb.u32), [hex(b) for b in wb.bytes])

# 4. Pointers, cast, memmove, memset, string_at
arr_type = c_int * 4
a1 = arr_type(10, 20, 30, 40)
a2 = arr_type()
memmove(byref(a2), byref(a1), sizeof(a1))
print("memmove:", list(a2))

cv = c_int(77)
ptr = pointer(cv)
ptr.contents.value = 88
# Pointer indexing via cast(a2, POINTER(c_int))
p_arr = cast(a2, POINTER(c_int))
p_arr[2] = 333
print("cast_ptr:", cv.value, p_arr[0], p_arr[1], p_arr[2], p_arr[3], a2[2])

buf = create_string_buffer(16)
memset(buf, ord("Z"), 5)
print("memset_string_at:", string_at(addressof(buf), 5))

# 5. Real libffi CFUNCTYPE callback into libc::qsort!
libc = CDLL("libc.so.6")
CMPFUNC = CFUNCTYPE(c_int, POINTER(c_int), POINTER(c_int))

def cmp_ints(pa, pb):
    va = pa.contents.value
    vb = pb.contents.value
    if va < vb:
        return -1
    if va > vb:
        return 1
    return 0

cb = CMPFUNC(cmp_ints)
nums = (c_int * 8)(42, -7, 19, 0, 100, 3, -7, 8)
libc.qsort.argtypes = [c_void_p, c_size_t, c_size_t, c_void_p]
libc.qsort.restype = None
libc.qsort(nums, len(nums), sizeof(c_int), cb)
print("qsort:", list(nums))

# 6. Variadic libc::snprintf call
out_buf = create_string_buffer(64)
libc.snprintf.argtypes = [c_char_p, c_size_t, c_char_p]
libc.snprintf.restype = c_int
n = libc.snprintf(out_buf, 64, b"%s=%d", b"ans", 42)
print("snprintf:", n, out_buf.value)
"#;
    assert_dual_backend_parity("ctypes_full", src, &dir);
}

#[test]
fn phase34_abc_typing_inspect_dataclasses_enum_parity() {
    let dir = fresh_dir("abc_typ_dc_enum");
    let src = r#"
from abc import ABC, ABCMeta, abstractmethod
from typing import (
    Generic, TypeVar, Protocol, runtime_checkable, Union, Optional,
    Literal, Annotated, TypedDict, NamedTuple, get_origin, get_args, get_type_hints,
)
import inspect
import dataclasses
from dataclasses import dataclass, field, FrozenInstanceError
import enum
from enum import Enum, IntEnum, StrEnum, Flag, IntFlag, auto, unique

# 1. ABC + @abstractmethod + virtual register() + __subclasshook__
class Shape(ABC):
    @abstractmethod
    def area(self):
        pass

try:
    Shape()
    print("abc_block: missed")
except TypeError:
    print("abc_block: caught")

class Square(Shape):
    def __init__(self, s):
        self.s = s
    def area(self):
        return self.s * self.s

sq = Square(5)
print("abc_concrete:", sq.area(), isinstance(sq, Shape), issubclass(Square, Shape))

class VirtualCircle:
    def area(self):
        return 3

Shape.register(VirtualCircle)
print("abc_virtual:", isinstance(VirtualCircle(), Shape), issubclass(VirtualCircle, Shape))

# 2. typing: Generic, Protocol + @runtime_checkable, PEP 604 |, TypedDict, NamedTuple
T = TypeVar("T")

class Box(Generic[T]):
    def __init__(self, item):
        self.item = item

print("generic_box:", Box(42).item, get_origin(list[int]) is list, get_args(dict[str, int]) == (str, int))
print("pep604:", isinstance(42, int | str), isinstance("hi", int | str), isinstance(3.5, int | str))
print("union_args:", get_args(Optional[int]) == (int, type(None)))

@runtime_checkable
class Drawable(Protocol):
    def draw(self) -> str:
        ...

class Canvas:
    def draw(self) -> str:
        return "canvas"

class Plain:
    pass

print("protocol:", isinstance(Canvas(), Drawable), isinstance(Plain(), Drawable))

class Movie(TypedDict):
    title: str
    year: int

mv = Movie(title="Dune", year=2021)
print("typeddict:", mv["title"], mv["year"], isinstance(mv, dict))

class Coord(NamedTuple):
    x: int
    y: int

c = Coord(3, 4)
print("namedtuple:", c.x, c.y, c[0], c[1], len(c), list(c), c._fields)

# 3. inspect.signature + bind + apply_defaults
def sample(a: int, b: str = "def", *args, flag: bool = False, **kw) -> int:
    return a

sig = inspect.signature(sample)
ba = sig.bind(10, "hi", 1, 2, flag=True, extra=9)
ba.apply_defaults()
print("sig_params:", list(sig.parameters.keys()))
print("sig_bound:", ba.arguments["a"], ba.arguments["b"], ba.arguments["args"], ba.arguments["flag"], ba.arguments["kw"])
ba2 = sig.bind(7)
ba2.apply_defaults()
print("sig_defaults:", ba2.arguments["b"], ba2.arguments["flag"], ba2.arguments["args"], ba2.arguments["kw"])

# 4. dataclasses: frozen=True, order=True, slots=True, default_factory, __post_init__, asdict/astuple/replace
@dataclass(frozen=True, order=True, slots=True)
class Item:
    price: int
    name: str
    tags: tuple = field(default_factory=lambda: ("std",))

i1 = Item(10, "apple")
i2 = Item(20, "banana")
i3 = dataclasses.replace(i1, price=15)
print("dc_ord:", i1 < i2, i3.price, i3.name, i3.tags)
print("dc_conv:", dataclasses.asdict(i1), dataclasses.astuple(i1), dataclasses.is_dataclass(i1))
print("dc_hashable:", len({i1, i2, Item(10, "apple")}))
try:
    i1.price = 99
    print("dc_frozen: missed")
except FrozenInstanceError:
    print("dc_frozen: caught")

# 5. enum: Enum, IntEnum, StrEnum, Flag, IntFlag, auto(), unique
@unique
class Color(Enum):
    RED = auto()
    GREEN = auto()
    BLUE = auto()

print("enum_basic:", len(Color), [c.value for c in Color], Color(2) is Color.GREEN, Color["BLUE"] is Color.BLUE)

class Status(StrEnum):
    OK = auto()
    FAIL = auto()

print("strenum:", str(Status.OK), Status.OK == "ok", Status.FAIL == "fail")

class Perm(IntFlag):
    R = auto()
    W = auto()
    X = auto()

rw = Perm.R | Perm.W
print("intflag:", int(rw), Perm.R in rw, Perm.X in rw, int(rw & Perm.W))

try:
    @unique
    class Dup(Enum):
        A = 1
        B = 1
    print("enum_unique: missed")
except ValueError:
    print("enum_unique: caught")
"#;
    assert_dual_backend_parity("abc_typ_dc_enum", src, &dir);
}
