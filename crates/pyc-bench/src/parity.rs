//! CPython `Lib/test`-derived language & standard-library parity gauntlet.
//!
//! Each suite module is executed with `/usr/bin/python3.14` and compiled AOT with `pyc`
//! (both Cranelift and LLVM `-O3` backends), asserting 100% byte-for-byte stdout and exit-code parity.

/// A single differential parity test module.
#[derive(Copy, Clone, Debug)]
pub struct ParitySuite {
    pub name: &'static str,
    pub category: &'static str,
    pub source: &'static str,
}

/// All 18 CPython `Lib/test`-derived parity modules.
pub const PARITY_SUITES: &[ParitySuite] = &[
    ParitySuite {
        name: "test_int_bigint",
        category: "Core Types",
        source: r#"
def fact(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r

print(fact(40))
print(-7 // 3, -7 % 3, 7 // -3, 7 % -3)
print((1 << 100) + (1 << 50) - 1)
print(0xdeadbeef ^ 0x12345678, (255 & 0x0f) | (1 << 12))
print(pow(3, 45, 1000000007))
print(divmod(1000000000000000000000007, 97))
print(sum(i * i for i in range(100000)))
"#,
    },
    ParitySuite {
        name: "test_float_math",
        category: "Core Types",
        source: r#"
import math
print(round(math.pi, 10), round(math.e, 10))
print(round(math.sqrt(2.0), 10), round(math.sin(1.23), 10), round(math.cos(1.23), 10))
print(round(math.log(100.0), 10), round(math.exp(2.5), 10), round(math.pow(2.5, 3.0), 10))
print(math.gcd(462, 1071), math.factorial(12))
print(math.isnan(float('nan')), math.isinf(float('inf')), math.isinf(float('-inf')))
print(round(3.14159, 2), round(2.5), round(3.5), int(7.9), float(42))

def sq_kernel(v):
    return math.sqrt(v)

print(sq_kernel(9.0), sq_kernel(16), sq_kernel(0.0), math.isnan(sq_kernel(float('nan'))))
try:
    sq_kernel(-1.0)
    print("missed-domain")
except ValueError:
    print("domain-err-ok")

orig_sqrt = math.sqrt
math.sqrt = lambda x: x + 100.0
print(sq_kernel(5.0))
math.sqrt = orig_sqrt
print(sq_kernel(25.0))
"#,
    },
    ParitySuite {
        name: "test_str_bytes",
        category: "Core Types",
        source: r#"
s = "  Hello, Python 3.14 World!  "
print(s.strip().lower(), s.strip().upper())
print("|".join(s.strip().split()))
print(s.replace("Python", "pyc").find("pyc"), "3.14" in s)
x = 42
y = 3.14159
print(f"{x=} {x:05d} {y:.3f} {'hi':>6}")
b = "café-Ω".encode("utf-8")
print(len(b), b.decode("utf-8"), b[:4], list(b"ABC"))
print("abcdefg"[1:6:2], "abcdefg"[::-1])
"#,
    },
    ParitySuite {
        name: "test_containers",
        category: "Core Types",
        source: r#"
xs = [i * 2 for i in range(10) if i % 2 == 0]
xs.append(99)
xs.insert(0, -1)
xs[2] = "widened"
print(xs, len(xs), xs.pop())

d = {k: k * k for k in range(6)}
d[10] = 100
print(sorted(d.items()), d.get(99, -1), 4 in d)

s1 = {1, 2, 3, 4}
s2 = {3, 4, 5, 6}
print(sorted(s1 | s2), sorted(s1 & s2), sorted(s1 - s2), sorted(s1 ^ s2))

a, *mid, z = [10, 20, 30, 40, 50]
print(a, mid, z)
"#,
    },
    ParitySuite {
        name: "test_closures_scopes",
        category: "Language",
        source: r#"
def make_counter(start=0):
    n = start
    def inc(step=1):
        nonlocal n
        n += step
        return n
    return inc

c1 = make_counter(10)
c2 = make_counter()
print(c1(), c1(5), c2(), c2(3), c1())

funcs = [lambda x, k=k: x + k for k in range(5)]
print([f(10) for f in funcs])

def kw_demo(a, b=2, *args, c=3, **kwargs):
    return (a, b, args, c, sorted(kwargs.items()))

print(kw_demo(1, 20, 30, 40, c=99, x=7, y=8))
"#,
    },
    ParitySuite {
        name: "test_oop_mro_descriptors",
        category: "Object Model",
        source: r#"
class Meta(type):
    def __new__(mcls, name, bases, ns):
        ns["tagged"] = name.upper()
        return super().__new__(mcls, name, bases, ns)

class Base(metaclass=Meta):
    def who(self):
        return ["Base"]

class Left(Base):
    def who(self):
        return ["Left"] + super().who()

class Right(Base):
    def who(self):
        return ["Right"] + super().who()

class Diamond(Left, Right):
    def who(self):
        return ["Diamond"] + super().who()

d = Diamond()
print(d.who(), d.tagged, [c.__name__ for c in Diamond.__mro__])

class Temp:
    __slots__ = ("_c",)
    def __init__(self, c):
        self._c = c
    @property
    def c(self):
        return self._c
    @c.setter
    def c(self, v):
        self._c = v
    @classmethod
    def zero(cls):
        return cls(0)
    @staticmethod
    def c_to_f(c):
        return c * 9 / 5 + 32

t = Temp.zero()
t.c = 25
print(t.c, Temp.c_to_f(t.c))

class Num:
    def __init__(self, v):
        self.v = v
    def __add__(self, other):
        if isinstance(other, Num):
            return Num(self.v + other.v)
        return NotImplemented
    def __radd__(self, other):
        return Num(other + self.v)
    def __repr__(self):
        return f"Num({self.v})"

print(Num(3) + Num(4), 10 + Num(5))
"#,
    },
    ParitySuite {
        name: "test_exceptions_groups",
        category: "Exceptions",
        source: r#"
out = []
try:
    try:
        raise ValueError("bad")
    except KeyError, ValueError:
        out.append("pep758_caught")
    finally:
        out.append("fin1")
except Exception:
    out.append("unexpected")

try:
    raise TypeError("typed")
except (KeyError, TypeError) as e:
    out.append(("bound", str(e)))

try:
    raise ExceptionGroup("eg", [ValueError("v1"), TypeError("t1"), ValueError("v2")])
except* ValueError as eg:
    out.append(("val_group", [str(e) for e in eg.exceptions]))
except* TypeError as eg:
    out.append(("type_group", [str(e) for e in eg.exceptions]))

print(out)
"#,
    },
    ParitySuite {
        name: "test_generators_async",
        category: "Coroutines",
        source: r#"
import asyncio
import contextvars

def sub(n):
    for i in range(n):
        yield i * i
    return n * 10

def delegator():
    r = yield from sub(5)
    yield r

print(list(delegator()))

def echo():
    x = yield "ready"
    while x is not None:
        x = yield x * 2

g = echo()
print(next(g), g.send(7), g.send(21))
g.close()

cv = contextvars.ContextVar("req", default="none")

async def worker(name, val):
    cv.set(name)
    await asyncio.sleep(0)
    return (cv.get(), val * val)

async def main():
    return await asyncio.gather(worker("a", 3), worker("b", 5), worker("c", 7))

print(asyncio.run(main()), cv.get())
"#,
    },
    ParitySuite {
        name: "test_pattern_matching",
        category: "Language",
        source: r#"
def classify(obj):
    match obj:
        case 0 | 1:
            return "bit"
        case [a, b] if a < b:
            return f"asc:{a},{b}"
        case [a, *rest]:
            return f"seq:{a}:{len(rest)}"
        case {"kind": k, "val": v}:
            return f"map:{k}={v}"
        case _:
            return "other"

items = [0, 1, [2, 5], [9, 3, 1], {"kind": "ok", "val": 42}, "z"]
print([classify(x) for x in items])
"#,
    },
    ParitySuite {
        name: "test_collections_itertools_functools",
        category: "Stdlib",
        source: r#"
import collections
import itertools
import functools

dq = collections.deque([1, 2, 3])
dq.appendleft(0)
dq.append(4)
print(list(dq), dq.popleft(), dq.pop())

dd = collections.defaultdict(int)
for ch in "abracadabra":
    dd[ch] += 1
print(sorted(dd.items()))

cnt = collections.Counter("mississippi")
print(cnt.most_common(2))

print(list(itertools.islice(itertools.chain([1, 2], [3, 4], [5]), 4)))
print(list(itertools.combinations([1, 2, 3, 4], 2)))
print(list(itertools.product([0, 1], ["a", "b"])))

add5 = functools.partial(lambda a, b: a + b, 5)
print(add5(10), functools.reduce(lambda a, b: a * b, [1, 2, 3, 4, 5]))

@functools.lru_cache(maxsize=64)
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)

print(fib(30))
"#,
    },
    ParitySuite {
        name: "test_json_csv_struct_base64",
        category: "Stdlib",
        source: r#"
import json
import struct
import base64
import hashlib
import zlib

payload = {"nums": [1, 2, 3], "ok": True, "none": None, "text": "pyc"}
enc = json.dumps(payload, sort_keys=True)
dec = json.loads(enc)
print(enc, dec["nums"], dec["ok"])

packed = struct.pack("<ih", 0x01020304, -7)
print(struct.unpack("<ih", packed))

b64 = base64.b64encode(b"hello pyc world")
print(b64, base64.b64decode(b64))

print(hashlib.sha256(b"pyc-compiler").hexdigest()[:16])
raw = b"repeat-data-" * 50
comp = zlib.compress(raw)
print(len(comp) < len(raw), zlib.decompress(comp) == raw, zlib.crc32(raw))
"#,
    },
    ParitySuite {
        name: "test_re_text",
        category: "Stdlib",
        source: r##"
import re

text = "order #1042 cost $19.95, order #2099 cost $3.50"
print(re.findall(r"#(\d+)", text))
m = re.search(r"cost \$(\d+\.\d+)", text)
print(m.group(0), m.group(1))
print(re.sub(r"#\d+", "#XXXX", text))
pat = re.compile(r"[a-z]+")
print(pat.findall("Alpha beta GAMMA delta"))
"##,
    },
    ParitySuite {
        name: "test_dataclasses_enum_fractions",
        category: "Stdlib",
        source: r#"
import dataclasses
import enum
import fractions
import bisect
import heapq

@dataclasses.dataclass
class Point:
    x: int
    y: int = 0

p1 = Point(3, 4)
p2 = Point(3, 4)
p3 = Point(5)
print(p1 == p2, p1 == p3, p3.x, p3.y)

class Color(enum.Enum):
    RED = 1
    GREEN = 2
    BLUE = 3

print(Color.RED.name, Color.GREEN.value, Color.RED == Color.RED)

f = fractions.Fraction(1, 3) + fractions.Fraction(1, 6)
print(f.numerator, f.denominator)

arr = [10, 20, 30, 40, 50]
print(bisect.bisect_left(arr, 30), bisect.bisect_right(arr, 30))

h = [5, 1, 8, 3, 2]
heapq.heapify(h)
print([heapq.heappop(h) for _ in range(len(h))])
"#,
    },
    ParitySuite {
        name: "test_os_pathlib_io_tempfile",
        category: "Stdlib",
        source: r#"
import io
import os
import pathlib
import tempfile

sio = io.StringIO()
sio.write("line1\nline2\n")
sio.seek(0)
print(sio.read().splitlines())

bio = io.BytesIO(b"abcdef")
print(bio.read(3), bio.read())

d = tempfile.mkdtemp(prefix="pyc_parity_")
p = pathlib.Path(d) / "sample.txt"
with open(str(p), "w") as f:
    f.write("hello-disk\n")
with open(str(p), "r") as f:
    content = f.read()
print(p.name, p.exists(), content.strip())
os.remove(str(p))
os.rmdir(d)
"#,
    },
    ParitySuite {
        name: "test_threading_gc_weakref",
        category: "Runtime",
        source: r#"
import gc
import queue
import threading
import weakref

q = queue.Queue()
lock = threading.Lock()
shared = [0]

def worker(start, count):
    local_sum = 0
    for i in range(start, start + count):
        local_sum += i
    with lock:
        shared[0] += local_sum
    q.put(local_sum)

threads = [threading.Thread(target=worker, args=(k * 100, 100)) for k in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()

vals = sorted([q.get() for _ in range(4)])
print(shared[0], vals)

class Box:
    def __init__(self, v):
        self.v = v

b = Box(77)
wr = weakref.ref(b)
print(wr().v)
del b
gc.collect()
print(wr() is None)
"#,
    },
    ParitySuite {
        name: "test_jit_eval_exec_dynamic",
        category: "Dynamic JIT",
        source: r#"
import colorsys

env = {"x": 6, "y": 7}
print(eval("x * y + 1", env))
exec("z = sum(i for i in range(10))", env)
print(env["z"])

code = compile("res = [i * i for i in range(6)]", "<dyn>", "exec")
ns = {}
exec(code, ns)
print(ns["res"])

hsv = colorsys.rgb_to_hsv(0.2, 0.4, 0.8)
print([round(v, 5) for v in hsv])
"#,
    },
    ParitySuite {
        name: "test_capi_extensions",
        category: "C-API Bridge",
        source: r#"
import array
import _bz2
import _decimal
import _sqlite3

d = _decimal.Decimal("12.34") * _decimal.Decimal("56.78")
print(str(d))

raw = b"pyc-bridge-compression-" * 20
comp = _bz2.BZ2Compressor().compress(raw)
c2 = _bz2.BZ2Compressor()
out = c2.compress(raw) + c2.flush()
print(_bz2.BZ2Decompressor().decompress(out) == raw)

conn = _sqlite3.connect(":memory:")
cur = conn.cursor()
cur.execute("CREATE TABLE t (k INT, v TEXT)")
cur.execute("INSERT INTO t VALUES (1, 'a'), (2, 'b')")
cur.execute("SELECT k, v FROM t ORDER BY k")
print(cur.fetchall())
conn.close()

arr = array.array("d", [1.5, 2.5, 3.5, 4.5])
mv = memoryview(arr)
print(len(mv), mv[0], mv[3], sum(arr))
"#,
    },
    ParitySuite {
        name: "test_stdlib_unittest_runner",
        category: "Stdlib",
        source: r#"
import unittest

class MathTests(unittest.TestCase):
    def test_add(self):
        self.assertEqual(2 + 2, 4)
        self.assertNotEqual(2 + 2, 5)
        self.assertTrue(10 > 3)
        self.assertFalse(1 > 9)
        self.assertIn("py", "python")

    def test_raises(self):
        with self.assertRaises(ZeroDivisionError):
            _ = 1 // 0

t = MathTests()
t.test_add()
t.test_raises()
print("unittest-ok")
"#,
    },
];
