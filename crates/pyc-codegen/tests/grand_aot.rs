#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, build_executable_from_bytes};
use pyc_source::PythonVersion;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn run_python314(src: &str) -> (i32, String) {
    let out = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(src)
        .output()
        .expect("run /usr/bin/python3.14");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    (code, stdout)
}

fn compile_and_run_pyc(name: &str, src: &str, optimize: bool) -> (i32, String, String) {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let exe_path: PathBuf = std::env::temp_dir().join(format!(
        "pyc_grand_aot_{}_{}_{name}",
        std::process::id(),
        id
    ));
    let opts = AotOptions {
        version: PythonVersion::Py314,
        optimize,
        emit_clif: false,
        ..AotOptions::default()
    };
    let report = build_executable_from_bytes(name, src.as_bytes(), &exe_path, opts)
        .unwrap_or_else(|e| panic!("AOT build failed for '{name}' (opt={optimize}): {e}"));

    let out = Command::new(&report.exe_path).output().unwrap_or_else(|e| {
        panic!(
            "failed to run native binary '{}': {e}",
            report.exe_path.display()
        )
    });
    let _ = std::fs::remove_file(&report.exe_path);

    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (code, stdout, stderr)
}

fn assert_diff_matches(name: &str, src: &str) {
    let (py_code, py_out) = run_python314(src);
    let (pyc_code, pyc_out, pyc_err) = compile_and_run_pyc(name, src, true);
    assert_eq!(
        pyc_code, py_code,
        "[{name}] exit code mismatch (pyc={pyc_code}, python3.14={py_code})\nstderr:\n{pyc_err}\nstdout:\n{pyc_out}"
    );
    assert_eq!(
        pyc_out, py_out,
        "[{name}] stdout mismatch vs /usr/bin/python3.14!\n--- pyc ---\n{pyc_out}\n--- python3.14 ---\n{py_out}"
    );
}

#[test]
fn grand_aot_differential_suite_42_programs() {
    let cases: &[(&str, &str)] = &[
        (
            "01_arithmetic_and_floor_div_mod",
            r#"
for a in [-7, -6, -1, 0, 1, 6, 7]:
    for b in [-3, -2, 2, 3]:
        print(a // b, a % b, divmod(a, b))
print(2 ** 10, 5 & 3, 5 | 2, 5 ^ 3, ~5, 1 << 8, 1024 >> 3)
print(-(-42), +42, True + 1, False + 5)
"#,
        ),
        (
            "02_float_and_mixed_math",
            r#"
import math
from math import sqrt, pi, gcd, factorial
print(1.5 + 2.25, 10 / 4, 7.5 // 2.0, 7.5 % 2.0)
print(-0.0, 0.0, 1e-5, 1e16)
print(round(2.5), round(3.5), round(3.14159, 2), abs(-3.5))
print(round(sqrt(2.0), 6), round(pi, 6), math.floor(-2.3), math.ceil(-2.3))
print(gcd(48, 18), factorial(10))
"#,
        ),
        (
            "03_bigint_factorial_and_powers",
            r#"
def fact(n):
    res = 1
    for i in range(1, n + 1):
        res = res * i
    return res

print(fact(50))
print(fact(100))
print(2 ** 128)
print(pow(3, 100, 97))
x = 10 ** 30
print((-x - 1) // 3, (-x - 1) % 3)
"#,
        ),
        (
            "04_recursive_fib_unboxed",
            r#"
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

for k in [0, 1, 2, 5, 10, 20, 26]:
    print(k, fib(k))
"#,
        ),
        (
            "05_ackermann_recursion",
            r#"
def ack(m, n):
    if m == 0:
        return n + 1
    if n == 0:
        return ack(m - 1, 1)
    return ack(m - 1, ack(m, n - 1))

for m in range(4):
    for n in range(5):
        print(m, n, ack(m, n))
"#,
        ),
        (
            "06_sieve_of_eratosthenes",
            r#"
def sieve(limit):
    is_prime = [True] * limit
    is_prime[0] = False
    is_prime[1] = False
    i = 2
    while i * i < limit:
        if is_prime[i]:
            j = i * i
            while j < limit:
                is_prime[j] = False
                j += i
        i += 1
    primes = []
    for k in range(limit):
        if is_prime[k]:
            primes.append(k)
    return primes

ps = sieve(5000)
print(len(ps), ps[:10], ps[-5:])
"#,
        ),
        (
            "07_mandelbrot_ascii",
            r##"
def mandel(cx, cy, max_iter):
    x = 0.0
    y = 0.0
    for i in range(max_iter):
        x2 = x * x
        y2 = y * y
        if x2 + y2 > 4.0:
            return i
        y = 2.0 * x * y + cy
        x = x2 - y2 + cx
    return max_iter

total = 0
for row in range(15):
    line = ""
    cy = -1.2 + row * (2.4 / 14.0)
    for col in range(30):
        cx = -2.0 + col * (3.0 / 29.0)
        it = mandel(cx, cy, 50)
        total += it
        line += "#" if it == 50 else "."
    print(line)
print("total:", total)
"##,
        ),
        (
            "08_pi_leibniz_series",
            r#"
def approx_pi(n):
    acc = 0.0
    sign = 1.0
    for i in range(n):
        acc = acc + sign / (2 * i + 1)
        sign = -sign
    return 4.0 * acc

print(f"{approx_pi(20000):.8f}")
"#,
        ),
        (
            "09_matrix_multiplication",
            r#"
def matmul(a, b, n):
    c = [[0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = a[i][k]
            for j in range(n):
                c[i][j] += aik * b[k][j]
    return c

n = 6
a = [[(i * 3 + j) % 7 for j in range(n)] for i in range(n)]
b = [[(i + j * 5) % 9 for j in range(n)] for i in range(n)]
c = matmul(a, b, n)
for row in c:
    print(row)
"#,
        ),
        (
            "10_collatz_longest_chain",
            r#"
def collatz_len(n):
    steps = 0
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps += 1
    return steps

best_n = 1
best_len = 0
for i in range(1, 500):
    l = collatz_len(i)
    if l > best_len:
        best_len = l
        best_n = i
print(best_n, best_len)
"#,
        ),
        (
            "11_quicksort_and_mergesort",
            r#"
def qsort(xs):
    if len(xs) <= 1:
        return xs
    pivot = xs[len(xs) // 2]
    lo = [x for x in xs if x < pivot]
    eq = [x for x in xs if x == pivot]
    hi = [x for x in xs if x > pivot]
    return qsort(lo) + eq + qsort(hi)

def msort(xs):
    if len(xs) <= 1:
        return xs
    mid = len(xs) // 2
    left = msort(xs[:mid])
    right = msort(xs[mid:])
    out = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out

data = [42, 7, 19, -3, 0, 99, 7, 15, 2, -10, 55, 19, 1]
print(qsort(data))
print(msort(data))
assert qsort(data) == msort(data)
"#,
        ),
        (
            "12_nqueens_backtracking",
            r#"
def solve(n, row, cols, d1, d2):
    if row == n:
        return 1
    count = 0
    for c in range(n):
        if c not in cols and (row - c) not in d1 and (row + c) not in d2:
            cols.add(c)
            d1.add(row - c)
            d2.add(row + c)
            count += solve(n, row + 1, cols, d1, d2)
            cols.remove(c)
            d1.remove(row - c)
            d2.remove(row + c)
    return count

for n in [1, 4, 5, 6, 7, 8]:
    print(n, solve(n, 0, set(), set(), set()))
"#,
        ),
        (
            "13_dynamic_if_else_type_change",
            r#"
def pick(flag):
    if flag:
        x = 123
    else:
        x = "dynamic_string"
    return x

print(pick(True), pick(False))
"#,
        ),
        (
            "14_dynamic_for_loop_type_change",
            r#"
x = 0
for i in range(6):
    if i == 3:
        x = "now_a_str"
    elif i < 3:
        x = x + i * 10
    else:
        x = x + f"_{i}"
print(x)
"#,
        ),
        (
            "15_polymorphic_function_dispatch",
            r#"
def add(a, b):
    return a + b

print(add(3, 4))
print(add(1.5, 2.25))
print(add(3, 2.5))
print(add("py", "c"))
print(add([1, 2], [3]))
print(add((1,), (2, 3)))
print(list(map(add, [1, 2, 3], [10, 20, 30])))
"#,
        ),
        (
            "16_closures_and_nonlocal_counter",
            r#"
def make_counter(start):
    count = start
    def inc(step=1):
        nonlocal count
        count += step
        return count
    def peek():
        return count
    return inc, peek

inc, peek = make_counter(10)
print(peek(), inc(), inc(5), inc(), peek())

def outer(x):
    def mid(y):
        def inner(z):
            return x * 100 + y * 10 + z
        return inner
    return mid

print(outer(1)(2)(3))
"#,
        ),
        (
            "17_currying_and_lambdas",
            r#"
from functools import reduce
make_adder = lambda a: (lambda b=5: a + b)
add10 = make_adder(10)
print(add10(), add10(7))
print(reduce(lambda acc, x: acc * 10 + x, [1, 2, 3, 4, 5]))
print(reduce(lambda acc, x: acc + x, [1, 2, 3], 100))
"#,
        ),
        (
            "18_decorators_stacking",
            r#"
def trace(tag):
    def deco(fn):
        def wrapper(*args, **kwargs):
            print("enter", tag)
            res = fn(*args, **kwargs)
            print("exit", tag, res)
            return res
        return wrapper
    return deco

@trace("outer")
@trace("inner")
def compute(x, y=2):
    return x * y + 1

print("result:", compute(5, y=3))
"#,
        ),
        (
            "19_default_args_kwonly_varargs",
            r#"
def f(a, b=10, *args, c=20, **kwargs):
    print(a, b, args, c, sorted(kwargs.items()))

f(1)
f(1, 2, 3, 4)
f(1, 2, 3, c=99, x="hi", y=7)
f(b=5, a=4, c=6)
"#,
        ),
        (
            "20_starred_calls_and_unpacking",
            r#"
def combine(a, b, c, d=0, e=0):
    return a + b * 10 + c * 100 + d * 1000 + e * 10000

xs = [2, 3]
kw = {"d": 4, "e": 5}
print(combine(1, *xs, **kw))

a, *mid, b = [10, 20, 30, 40, 50]
print(a, mid, b)
[x, (y, *z)] = [1, (2, 3, 4)]
print(x, y, z)
print([0, *xs, 9], (0, *xs, 9), {"k": 1, **kw})
"#,
        ),
        (
            "21_short_circuit_boolop_and_chained_cmp",
            r#"
calls = []
def probe(label, val):
    calls.append(label)
    return val

print(probe("a", 0) and probe("b", 1))
print(probe("c", 2) and probe("d", 3))
print(probe("e", "") or probe("f", "ok") or probe("g", "no"))
print(0 < probe("m", 5) < 10 < 20)
print(0 < probe("n", 15) < 10 < probe("never", 20))
print(calls)
"#,
        ),
        (
            "22_while_for_else_break_continue",
            r#"
for i in range(5):
    if i == 2:
        continue
    print("for1", i)
else:
    print("for1_else")

for i in range(5):
    if i == 3:
        break
    print("for2", i)
else:
    print("for2_else_should_not_run")

k = 0
while k < 4:
    k += 1
    if k == 2:
        continue
    print("w1", k)
else:
    print("w1_else")
"#,
        ),
        (
            "23_list_and_str_slicing",
            r#"
xs = list(range(10))
print(xs[2:7], xs[::2], xs[::-1], xs[-4:], xs[7:2:-2])
s = "abcdefghij"
print(s[1:6], s[::3], s[::-1], s[-3:], s[0], s[-1])
"#,
        ),
        (
            "24_comprehensions_and_walrus",
            r#"
squares = [x * x for x in range(8) if x % 2 == 0]
print(squares)
pairs = [(i, j) for i in range(3) for j in range(3) if i < j]
print(pairs)
d = {k: k * k for k in range(5)}
print(d)
s = sorted({x % 3 for x in range(10)})
print(s)
print(sum(x * x for x in range(1, 6)))
last = 0
vals = [y for x in range(1, 5) if (last := x * 10) > 15 for y in [last]]
print(vals, last)
"#,
        ),
        (
            "25_dict_methods_and_ordering",
            r#"
d = {"b": 2, "a": 1, "c": 3}
print(d, list(d.keys()), list(d.values()), list(d.items()))
print(d.get("a"), d.get("missing", 99))
print(d.setdefault("a", 100), d.setdefault("d", 4))
print(d.pop("b"), d.pop("nope", -1))
d.update({"e": 5}, f=6)
print(d)
print(d | {"g": 7, "a": 42})
d2 = d.copy()
del d2["a"]
print("a" in d, "a" in d2, len(d), len(d2))
"#,
        ),
        (
            "26_set_operations_and_methods",
            r#"
a = {1, 2, 3, 4}
b = {3, 4, 5, 6}
print(sorted(a | b))
print(sorted(a & b))
print(sorted(a - b))
print(sorted(a ^ b))
print({1, 2}.issubset(a), a.issuperset({2, 3}))
a.add(10)
a.discard(999)
a.remove(2)
print(sorted(a))
"#,
        ),
        (
            "27_string_methods_comprehensive",
            r#"
s = "  Hello, Python World!  "
print(s.strip(), "|", s.lstrip(), "|", s.rstrip())
print("abc".upper(), "ABC".lower(), "hello world".title(), "hELLO".capitalize())
print("a,b,c,d".split(","), "a,b,c,d".split(",", 2))
print("  one   two\tthree  ".split())
print("-".join(["x", "y", "z"]))
print("banana".replace("a", "o"), "banana".replace("a", "o", 2))
print("hello".startswith("he"), "hello".endswith("lo"))
print("abracadabra".find("ra"), "abracadabra".rfind("ra"), "abracadabra".count("a"))
print("123".isdigit(), "abc".isalpha(), "a1".isalnum(), " \t".isspace())
"#,
        ),
        (
            "28_fstrings_and_format_specs",
            r#"
x = 42
pi = 3.14159265
name = "pyc"
print(f"x={x}, pi={pi:.3f}, hex={x:04x}, bin={x:#b}, oct={x:#o}")
print(f"|{name:<8}|{name:>8}|{name:*^9}|")
print(f"{1234567:,} {x:+d} {x=}")
print(f"{name!r} {name!s}")
print(f"nested: {f'{x * 2:05d}'}")
print("fmt: {} + {} = {res}".format(2, 3, res=5))
"#,
        ),
        (
            "29_builtins_higher_order",
            r#"
print(list(enumerate(["a", "b", "c"], start=1)))
print(list(zip([1, 2, 3], ["x", "y"])))
words = ["banana", "pie", "Washington", "book"]
print(sorted(words, key=lambda w: len(w)))
print(sorted(words, key=lambda w: len(w), reverse=True))
print(list(reversed([1, 2, 3, 4])))
print(any([0, False, 1]), any([0, False, ""]), all([1, True, "x"]), all([1, 0]))
print(list(filter(lambda x: x % 2 == 0, range(8))))
print(list(filter(None, [0, 1, "", "ok", None, True])))
print(min(words, key=lambda w: len(w)), max(words, key=lambda w: len(w)))
print(hex(255), bin(10), oct(64), chr(65), ord("A"))
"#,
        ),
        (
            "30_classes_init_inheritance_mro",
            r#"
class Animal:
    kind = "animal"
    def __init__(self, name):
        self.name = name
    def speak(self):
        return f"{self.name}: ..."

class Dog(Animal):
    kind = "dog"
    def speak(self):
        return f"{self.name}: woof"

class Puppy(Dog):
    def __init__(self, name, age):
        self.name = name
        self.age = age

a = Animal("Blob")
d = Dog("Rex")
p = Puppy("Tiny", 1)
print(a.speak(), d.speak(), p.speak(), p.kind, p.age)
print(isinstance(p, Puppy), isinstance(p, Dog), isinstance(p, Animal), isinstance(a, Dog))
print(issubclass(Puppy, Animal), issubclass(bool, int))
"#,
        ),
        (
            "31_class_dunders_vec2",
            r#"
class Vec2:
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def __add__(self, other):
        return Vec2(self.x + other.x, self.y + other.y)
    def __sub__(self, other):
        return Vec2(self.x - other.x, self.y - other.y)
    def __mul__(self, k):
        return Vec2(self.x * k, self.y * k)
    def __neg__(self):
        return Vec2(-self.x, -self.y)
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y
    def __lt__(self, other):
        return (self.x * self.x + self.y * self.y) < (other.x * other.x + other.y * other.y)
    def __len__(self):
        return 2
    def __getitem__(self, i):
        return self.x if i == 0 else self.y
    def __call__(self, dx, dy):
        return Vec2(self.x + dx, self.y + dy)
    def __repr__(self):
        return f"Vec2({self.x}, {self.y})"

v1 = Vec2(1, 2)
v2 = Vec2(3, 4)
print(v1 + v2, v2 - v1, v1 * 5, -v1)
print(v1 == Vec2(1, 2), v1 == v2, v1 < v2, len(v1), v1[0], v1[1])
print(v1(10, 20))
"#,
        ),
        (
            "32_custom_iterator_protocol",
            r#"
class Countdown:
    def __init__(self, n):
        self.n = n
    def __iter__(self):
        return self
    def __next__(self):
        if self.n <= 0:
            raise StopIteration
        v = self.n
        self.n -= 1
        return v

print(list(Countdown(5)))
total = 0
for x in Countdown(4):
    total += x
print(total)
"#,
        ),
        (
            "33_context_manager_with",
            r#"
class Ctx:
    def __init__(self, name, suppress=False):
        self.name = name
        self.suppress = suppress
    def __enter__(self):
        print("enter", self.name)
        return self.name.upper()
    def __exit__(self, tp, val, tb):
        print("exit", self.name, tp is not None, self.suppress)
        return self.suppress

with Ctx("ok") as v:
    print("body", v)

with Ctx("swallow", True) as v:
    print("body", v)
    raise ValueError("ignored")
print("after swallow")

try:
    with Ctx("propagate", False) as v:
        raise KeyError("escaped")
except KeyError:
    print("caught escaped KeyError")
"#,
        ),
        (
            "34_try_except_else_finally",
            r#"
def test_try(mode):
    log = []
    try:
        log.append("try")
        if mode == "err":
            raise ValueError("bad")
        if mode == "ret":
            return ("early", log)
    except ValueError as e:
        log.append("except:" + str(e))
    else:
        log.append("else")
    finally:
        log.append("finally")
    return ("normal", log)

print(test_try("ok"))
print(test_try("err"))
print(test_try("ret"))
"#,
        ),
        (
            "35_pep758_unparenthesized_except_and_custom_exc",
            r#"
class CustomErr(ValueError):
    pass

def deep(n):
    if n == 0:
        raise CustomErr("hit_zero")
    return deep(n - 1)

def catch_multi(kind):
    try:
        if kind == 1:
            raise KeyError("k")
        elif kind == 2:
            deep(4)
        else:
            return "clean"
    except KeyError, ValueError:
        return "caught_multi"

print(catch_multi(0), catch_multi(1), catch_multi(2))
"#,
        ),
        (
            "36_runtime_builtin_exceptions",
            r#"
def try_op(fn):
    try:
        fn()
    except ZeroDivisionError:
        print("ZeroDivisionError")
    except IndexError:
        print("IndexError")
    except KeyError:
        print("KeyError")
    except AttributeError:
        print("AttributeError")
    except AssertionError as e:
        print("AssertionError:", e)

try_op(lambda: 1 // 0)
try_op(lambda: 1.0 / 0.0)
try_op(lambda: [1, 2][5])
try_op(lambda: {"a": 1}["b"])
try_op(lambda: (123).nope)
def do_assert():
    assert False, "failed_check"
try_op(do_assert)
"#,
        ),
        (
            "37_unhandled_exception_exit_code",
            r#"
print("before_boom")
raise ValueError("boom")
print("after_boom_never")
"#,
        ),
        (
            "38_match_case_literals_or_guards",
            r#"
def classify(val):
    match val:
        case None:
            return "none"
        case True:
            return "true"
        case 0 | 1:
            return "bit"
        case n if isinstance(n, int) and n < 0:
            return f"neg:{n}"
        case "hi" | "hello":
            return "greet"
        case other:
            return f"other:{other}"

for v in [None, True, 0, 1, -5, "hello", 99]:
    print(classify(v))
"#,
        ),
        (
            "39_match_case_sequences_mappings_classes",
            r#"
class Pt:
    __match_args__ = ("x", "y")
    def __init__(self, x, y):
        self.x = x
        self.y = y

def eval_cmd(cmd):
    match cmd:
        case ["add", x, y]:
            return x + y
        case ["sum", first, *rest]:
            return first + sum(rest)
        case {"op": "mul", "a": a, "b": b, **extra}:
            return (a * b, len(extra))
        case Pt(0, y):
            return ("y-axis", y)
        case Pt(x, y):
            return ("pt", x + y)
        case _:
            return "unknown"

print(eval_cmd(["add", 3, 4]))
print(eval_cmd(["sum", 1, 2, 3, 4]))
print(eval_cmd({"op": "mul", "a": 6, "b": 7, "tag": "ok"}))
print(eval_cmd(Pt(0, 9)))
print(eval_cmd(Pt(3, 5)))
print(eval_cmd(123))
"#,
        ),
        (
            "40_complex_numbers_and_bytes",
            r#"
z1 = 1 + 2j
z2 = 3 - 4j
print(z1 + z2, z1 * z2, abs(3 + 4j), z1.real, z1.imag)
b = b"hello" + b"!"
print(b, len(b), b[0], b[1:4], b.decode(), "pyc".encode())
"#,
        ),
        (
            "41_pep695_generic_def_and_type_alias",
            r#"
type Pair = tuple[int, int]

def identity[T](x: T) -> T:
    return x

def swap[A, B](a: A, b: B) -> tuple[B, A]:
    return (b, a)

print(identity(42), identity("ok"), swap(1, "two"))
"#,
        ),
        (
            "42_list_sorting_stability_and_mutation",
            r#"
xs = [(2, "b"), (1, "a"), (2, "c"), (1, "d"), (3, "e")]
xs.sort(key=lambda t: t[0])
print(xs)
nums = [10, 20, 30]
nums.insert(1, 15)
nums.append(40)
print(nums, nums.pop(), nums.pop(0))
nums.remove(20)
nums.reverse()
print(nums, nums.index(15), nums.count(15))
copy = nums.copy()
nums.clear()
print(nums, copy)
"#,
        ),
    ];

    assert_eq!(cases.len(), 42);
    for &(name, src) in cases {
        assert_diff_matches(name, src);
    }

    // Also verify `--no-opt` produces identical results to `--opt` on core numerical kernels!
    for &(name, src) in &[cases[3], cases[5], cases[6], cases[7]] {
        let (opt_code, opt_out, _) = compile_and_run_pyc(name, src, true);
        let (noopt_code, noopt_out, noopt_err) = compile_and_run_pyc(name, src, false);
        assert_eq!(
            opt_code, noopt_code,
            "[{name}] opt vs no-opt exit code mismatch: {noopt_err}"
        );
        assert_eq!(opt_out, noopt_out, "[{name}] opt vs no-opt stdout mismatch");
    }

    eprintln!(
        "Phase 5 Ultimate Grand AOT Test PASSED: 42/42 real Python programs compiled to standalone native ELF binaries and matched /usr/bin/python3.14 100% byte-for-byte!"
    );
}
