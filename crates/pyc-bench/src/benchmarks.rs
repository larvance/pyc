//! `pyperformance`-style macro-benchmark suite comparing CPython 3.14 against `pyc`
//! across Cranelift, LLVM `-O3`, and PGO + LLVM `-O3`.

/// A single self-contained Python macro-benchmark.
#[derive(Copy, Clone, Debug)]
pub struct MacroBenchmark {
    pub name: &'static str,
    pub category: &'static str,
    /// If true, this benchmark benefits from PGO profile collection + specialization.
    pub pgo_featured: bool,
    pub source: &'static str,
}

/// 11 macro-benchmarks spanning recursion, scalar loops, homogeneous arrays, OOP/SROA,
/// dynamic dispatch (PGO), fused comprehensions, and stdlib JSON/regex workloads.
pub const MACRO_BENCHMARKS: &[MacroBenchmark] = &[
    MacroBenchmark {
        name: "fib(36)",
        category: "Recursion (i64)",
        pgo_featured: false,
        source: r#"
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

print(fib(36))
"#,
    },
    MacroBenchmark {
        name: "nbody(300K)",
        category: "FP Physics (f64)",
        pgo_featured: false,
        source: r#"
import math

def run_nbody(n):
    # 3-body Sun-Jupiter-Saturn orbital integration (unboxed f64 scalars)
    x0, y0, z0 = 0.0, 0.0, 0.0
    vx0, vy0, vz0 = -0.00016, 0.00024, 0.00001
    m0 = 39.47841760435743

    x1, y1, z1 = 4.84143144246472090, -1.16032004402742839, -0.103622044471123109
    vx1, vy1, vz1 = 0.6063263929958320, 2.811986844916260, -0.02521836165988763
    m1 = 0.03769367487038949

    x2, y2, z2 = 8.34336671824457987, 4.12479856412430479, -0.403523417114321381
    vx2, vy2, vz2 = -1.0107743461787924, 1.8256623712304119, 0.00841576137658415
    m2 = 0.011286326131968767

    dt = 0.01
    for _ in range(n):
        dx = x0 - x1
        dy = y0 - y1
        dz = z0 - z1
        d2 = dx * dx + dy * dy + dz * dz
        mag = dt / (d2 * math.sqrt(d2))
        vx0 -= dx * m1 * mag
        vy0 -= dy * m1 * mag
        vz0 -= dz * m1 * mag
        vx1 += dx * m0 * mag
        vy1 += dy * m0 * mag
        vz1 += dz * m0 * mag

        dx = x0 - x2
        dy = y0 - y2
        dz = z0 - z2
        d2 = dx * dx + dy * dy + dz * dz
        mag = dt / (d2 * math.sqrt(d2))
        vx0 -= dx * m2 * mag
        vy0 -= dy * m2 * mag
        vz0 -= dz * m2 * mag
        vx2 += dx * m0 * mag
        vy2 += dy * m0 * mag
        vz2 += dz * m0 * mag

        dx = x1 - x2
        dy = y1 - y2
        dz = z1 - z2
        d2 = dx * dx + dy * dy + dz * dz
        mag = dt / (d2 * math.sqrt(d2))
        vx1 -= dx * m2 * mag
        vy1 -= dy * m2 * mag
        vz1 -= dz * m2 * mag
        vx2 += dx * m1 * mag
        vy2 += dy * m1 * mag
        vz2 += dz * m1 * mag

        x0 += dt * vx0
        y0 += dt * vy0
        z0 += dt * vz0
        x1 += dt * vx1
        y1 += dt * vy1
        z1 += dt * vz1
        x2 += dt * vx2
        y2 += dt * vy2
        z2 += dt * vz2

    return x0 + y1 + z2

print(round(run_nbody(300000), 9))
"#,
    },
    MacroBenchmark {
        name: "spectral_norm(220)",
        category: "Linear Algebra",
        pgo_featured: false,
        source: r#"
import math

def eval_a(i, j):
    ij = i + j
    return 1.0 / (ij * (ij + 1) // 2 + i + 1)

def mul_av(n, u, out):
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += eval_a(i, j) * u[j]
        out[i] = s

def mul_atv(n, u, out):
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += eval_a(j, i) * u[j]
        out[i] = s

def spectral(n):
    u = [1.0] * n
    v = [0.0] * n
    tmp = [0.0] * n
    for _ in range(10):
        mul_av(n, u, tmp)
        mul_atv(n, tmp, v)
        mul_av(n, v, tmp)
        mul_atv(n, tmp, u)
    vbv = 0.0
    vv = 0.0
    for i in range(n):
        vbv += u[i] * v[i]
        vv += v[i] * v[i]
    return math.sqrt(vbv / vv)

print(round(spectral(220), 9))
"#,
    },
    MacroBenchmark {
        name: "fannkuch(9)",
        category: "Permutations (list[i64])",
        pgo_featured: false,
        source: r#"
def fannkuch(n):
    perm = list(range(n))
    perm1 = list(range(n))
    count = [0] * n
    max_flips = 0
    checksum = 0
    perm_count = 0
    r = n
    while True:
        while r != 1:
            count[r - 1] = r
            r -= 1
        for i in range(n):
            perm[i] = perm1[i]
        flips = 0
        k = perm[0]
        while k != 0:
            i = 0
            j = k
            while i < j:
                t = perm[i]
                perm[i] = perm[j]
                perm[j] = t
                i += 1
                j -= 1
            flips += 1
            k = perm[0]
        if flips > max_flips:
            max_flips = flips
        if perm_count % 2 == 0:
            checksum += flips
        else:
            checksum -= flips
        while True:
            if r == n:
                return checksum, max_flips
            p0 = perm1[0]
            i = 0
            while i < r:
                perm1[i] = perm1[i + 1]
                i += 1
            perm1[r] = p0
            count[r] -= 1
            if count[r] > 0:
                break
            r += 1
        perm_count += 1

c, m = fannkuch(9)
print(c, m)
"#,
    },
    MacroBenchmark {
        name: "mandelbrot(400x400)",
        category: "FP Compute",
        pgo_featured: false,
        source: r#"
def mandelbrot_point(cr, ci, max_iter):
    zr = 0.0
    zi = 0.0
    for i in range(max_iter):
        zr2 = zr * zr
        zi2 = zi * zi
        if zr2 + zi2 > 4.0:
            return i
        zi = 2.0 * zr * zi + ci
        zr = zr2 - zi2 + cr
    return max_iter

def run_mandelbrot(size):
    total = 0
    inv = 1.0 / size
    for y in range(size):
        ci = -1.2 + 2.4 * y * inv
        for x in range(size):
            cr = -2.0 + 3.0 * x * inv
            total += mandelbrot_point(cr, ci, 50)
    return total

print(run_mandelbrot(400))
"#,
    },
    MacroBenchmark {
        name: "sieve(500K x8)",
        category: "Homogeneous list[bool]",
        pgo_featured: false,
        source: r#"
def sieve(n):
    is_prime = [True] * (n + 1)
    is_prime[0] = False
    is_prime[1] = False
    p = 2
    while p * p <= n:
        if is_prime[p]:
            for m in range(p * p, n + 1, p):
                is_prime[m] = False
        p += 1
    cnt = 0
    for i in range(2, n + 1):
        if is_prime[i]:
            cnt += 1
    return cnt

def bench():
    t = 0
    for _ in range(8):
        t += sieve(500000)
    return t

print(bench())
"#,
    },
    MacroBenchmark {
        name: "oop_physics(400K)",
        category: "OOP + SROA + Shapes",
        pgo_featured: false,
        source: r#"
class Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

    def add(self, o):
        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def scale(self, s):
        return Vec3(self.x * s, self.y * s, self.z * s)

    def dot(self, o):
        return self.x * o.x + self.y * o.y + self.z * o.z

def simulate(steps):
    p = Vec3(0.0, 0.0, 0.0)
    v = Vec3(1.0, 2.0, -0.5)
    g = Vec3(0.0, -9.81, 0.0)
    dt = 0.001
    acc = 0.0
    for _ in range(steps):
        v = v.add(g.scale(dt))
        p = p.add(v.scale(dt))
        acc += p.dot(v)
    return acc

print(round(simulate(400000), 4))
"#,
    },
    MacroBenchmark {
        name: "matmul(150x150 x3)",
        category: "2D BCE + SIMD",
        pgo_featured: false,
        source: r#"
def matmul(a, b, c, n):
    for i in range(n):
        row_i = i * n
        for j in range(n):
            s = 0.0
            for k in range(n):
                s = s + a[row_i + k] * b[k * n + j]
            c[row_i + j] = s
    total = 0.0
    for idx in range(n * n):
        total = total + c[idx]
    return total

def run_matmul(n):
    m = n * n
    a = [((i * 7 + 3) % 100) * 0.01 for i in range(m)]
    b = [((i * 11 + 5) % 100) * 0.01 for i in range(m)]
    c = [0.0] * m
    res = 0.0
    for _ in range(3):
        res = matmul(a, b, c, n)
    return res

print(round(run_matmul(150), 3))
"#,
    },
    MacroBenchmark {
        name: "pgo_dispatch(1.5M)",
        category: "PGO Dynamic Dispatch",
        pgo_featured: true,
        source: r#"
def kernel(x, y):
    return x * 3 + y - 1

def dispatch_loop(fn, n):
    acc = 0
    for i in range(n):
        acc += fn(i & 255, i & 63)
    return acc

print(dispatch_loop(kernel, 1500000))
"#,
    },
    MacroBenchmark {
        name: "fused_arrays(150K x8)",
        category: "Buffer Comp Fusion",
        pgo_featured: false,
        source: r#"
def run_fused(n, reps):
    a = [float(i % 97) * 0.1 for i in range(n)]
    b = [float(i % 53) * 0.2 for i in range(n)]
    total = 0.0
    for _ in range(reps):
        c = [a[i] * 2.5 + b[i] * 0.75 for i in range(n)]
        total += c[0] + c[n - 1]
    return total

print(round(run_fused(150000, 8), 4))
"#,
    },
    MacroBenchmark {
        name: "json_regex(2K)",
        category: "Stdlib JSON + Regex",
        pgo_featured: false,
        source: r#"
import json
import re

def run_workload(n):
    pat = re.compile(r"item_(\d+)")
    total = 0
    for i in range(n):
        rec = {"id": i, "tag": f"item_{i}", "vals": [i, i + 1, i + 2]}
        s = json.dumps(rec)
        back = json.loads(s)
        m = pat.search(back["tag"])
        if m:
            total += int(m.group(1)) + back["vals"][2]
    return total

print(run_workload(2000))
"#,
    },
];
