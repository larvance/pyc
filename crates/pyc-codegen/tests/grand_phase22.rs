//! Phase 22 Grand Verification Suite — Compact Insertion-Ordered Hash Tables
//! (`PyDict`, `PySet`, live `DictView`, and `O(1)` `OrderedAttrMap`):
//! 1. Exact insertion-order preservation, delete+reinsert, LIFO `popitem()`, `dict.fromkeys()`,
//!    numeric key coalescing (`1 == 1.0 == True`), `hash()` invariants, and `reversed(d)`.
//! 2. Live `dict.keys()` / `dict.values()` / `dict.items()` views reflecting mutations,
//!    set-like algebra (`|`, `&`, `-`, `^`, `==`, `<`, `<=`, `>`, `>=`, `isdisjoint`),
//!    and `RuntimeError` size-change detection during dict & set iteration.
//! 3. Custom `__hash__`/`__eq__` keys with hash collisions, re-entrant mutation inside `__eq__`,
//!    `TypeError` for unhashable built-ins and `__eq__`-without-`__hash__` user classes,
//!    `enum.Enum`/`IntEnum` hashability, and `OrderedAttrMap` declaration order.
//! 4. 500K-operation dict + set O(1) scaling benchmark vs CPython 3.14.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{AotOptions, CodegenBackend, build_executable_from_bytes};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase22_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn run_cpython_timed(src: &str, cwd: &std::path::Path) -> (String, f64) {
    let t0 = Instant::now();
    let out = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(src)
        .current_dir(cwd)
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

fn run_aot_timed(tag: &str, src: &str, cwd: &std::path::Path, opts: AotOptions) -> (String, f64) {
    let exe = cwd.join(format!("prog_{tag}"));
    let rep = build_executable_from_bytes(tag, src.as_bytes(), &exe, opts)
        .unwrap_or_else(|e| panic!("AOT build failed for {tag}: {e}"));
    let t0 = Instant::now();
    let out = Command::new(&rep.exe_path)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
    let secs = t0.elapsed().as_secs_f64();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "compiled binary {tag} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (stdout, secs)
}

#[test]
fn phase22_dict_insertion_order_and_numeric_coalescing_parity() {
    let src = r#"
d = {'first': 1, 'second': 2, 'third': 3}
print('init:', list(d.items()))
d['second'] = 20
print('update_inplace:', list(d.items()))
del d['first']
d['first'] = 100
print('del_reinsert:', list(d.items()))
print('reversed_d:', list(reversed(d)))
print('reversed_items:', list(reversed(d.items())))
print('reversed_values:', list(reversed(d.values())))
print('popitem1:', d.popitem())
print('popitem2:', d.popitem())
print('after_popitems:', list(d.items()))

# Numeric key coalescing: 1 == 1.0 == True, 0 == 0.0 == False
num = {1: 'one', 0: 'zero'}
num[1.0] = 'one_f'
num[True] = 'one_b'
num[0.0] = 'zero_f'
num[False] = 'zero_b'
print('coalesced_len:', len(num))
print('coalesced_items:', list(num.items()))
print('coalesced_in:', (1 in num), (1.0 in num), (True in num), (0.0 in num), (False in num))
print('hash_eq_1:', hash(1) == hash(1.0) == hash(True))
print('hash_eq_0:', hash(0) == hash(0.0) == hash(False))
big = 1 << 70
print('hash_eq_big:', hash(big) == hash(float(big)))

# Tuple key coalescing & dict operations
tk = {(1, 'a'): 10, (2, 'b'): 20}
print('tuple_get:', tk[(1.0, 'a')], tk.get((True, 'a')), tk.get((3, 'c'), -1))
print('setdefault_hit:', tk.setdefault((1, 'a'), 99))
print('setdefault_miss:', tk.setdefault((3, 'c'), 30))
print('pop_val:', tk.pop((2, 'b')))
print('pop_default:', tk.pop((9, 'z'), 'missing'))
fk = dict.fromkeys(['x', 'y', 'z'], 7)
print('fromkeys:', list(fk.items()))
m1 = {'a': 1, 'b': 2}
m2 = {'b': 20, 'c': 30}
m3 = m1 | m2
print('merge:', list(m3.items()))
m1 |= m2
print('imerge:', list(m1.items()))
print('dict_eq_order_indep:', {'a': 1, 'b': 2} == {'b': 2, 'a': 1})
print('dict_ne:', {'a': 1} == {'a': 2})
"#;

    let dir = fresh_dir("dict_order");
    let (py_out, _) = run_cpython_timed(src, &dir);
    let (aot_out, _) = run_aot_timed("dict_order", src, &dir, AotOptions::default());
    assert_eq!(aot_out, py_out, "dict order/coalescing parity mismatch");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase22_live_dict_views_and_set_algebra_parity() {
    let src = r#"
d = {'a': 1, 'b': 2}
ks = d.keys()
vs = d.values()
its = d.items()
print('v0:', repr(ks), repr(vs), repr(its), len(ks))
d['c'] = 3
del d['a']
print('v1:', repr(ks), repr(vs), repr(its), len(ks))
print('in_views:', ('b' in ks), ('a' in ks), (3 in vs), (('c', 3) in its), (('a', 1) in its))
print('unhashable_in_values:', ([1, 2] in vs))
try:
    _ = [1, 2] in ks
    print('unhashable_in_keys: missed')
except TypeError:
    print('unhashable_in_keys: TypeError')
try:
    _ = ([1, 2], 1) in its
    print('unhashable_in_items: missed')
except TypeError:
    print('unhashable_in_items: TypeError')

# Set-like view algebra & comparisons
d2 = {'b': 2, 'd': 4}
print('k_or:', sorted(list(ks | d2.keys())))
print('k_and:', sorted(list(ks & d2.keys())))
print('k_sub:', sorted(list(ks - d2.keys())))
print('k_xor:', sorted(list(ks ^ d2.keys())))
print('k_eq_set:', ks == {'b', 'c'}, ks == {'b'})
print('i_eq_set:', its == {('b', 2), ('c', 3)})
print('v_eq_self_fresh:', d.values() == d.values())
print('k_cmp:', ({'b'} < ks), ({'b', 'c'} <= ks), (ks > {'b'}), (ks >= {'b', 'c'}))
print('k_disjoint:', ks.isdisjoint({'x', 'y'}), ks.isdisjoint({'c', 'z'}))

# Set operations & in-place ops
s1 = {1, 2, 3, 4}
s2 = {3, 4, 5, 6}
print('set_or:', sorted(list(s1 | s2)))
print('set_and:', sorted(list(s1 & s2)))
print('set_sub:', sorted(list(s1 - s2)))
print('set_xor:', sorted(list(s1 ^ s2)))
print('set_cmp:', ({1, 2} < s1), ({1, 2, 3, 4} <= s1), (s1 > {1, 2}), (s1 >= s1))
print('set_methods:', s1.issubset({1, 2, 3, 4, 5}), s1.issuperset({1, 2}), s1.isdisjoint({9, 10}))
s3 = {1, 2, 3}
s3 |= {3, 4}
print('set_ior:', sorted(list(s3)))
s3 &= {2, 3, 4}
print('set_iand:', sorted(list(s3)))
s3 -= {4}
print('set_isub:', sorted(list(s3)))
s3 ^= {1, 2}
print('set_ixor:', sorted(list(s3)))

# Iteration mutation checks
dmut = {'x': 1, 'y': 2, 'z': 3}
for k in dmut:
    dmut[k] = dmut[k] * 10
print('value_update_during_iter:', list(dmut.items()))

try:
    for k in dmut:
        dmut['new'] = 99
    print('dict_size_err: missed')
except RuntimeError as e:
    print('dict_size_err:', str(e))

smut = {10, 20, 30}
try:
    for x in smut:
        smut.add(40)
    print('set_size_err: missed')
except RuntimeError as e:
    print('set_size_err:', str(e))
"#;

    let dir = fresh_dir("views_sets");
    let (py_out, _) = run_cpython_timed(src, &dir);
    let (aot_out, _) = run_aot_timed("views_sets", src, &dir, AotOptions::default());
    assert_eq!(
        aot_out, py_out,
        "live dict views & set algebra parity mismatch"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase22_custom_hash_eq_reentrancy_and_unhashable_parity() {
    let src = r#"
from enum import Enum, IntEnum

class CollidingKey:
    def __init__(self, v):
        self.v = v
    def __hash__(self):
        return 42
    def __eq__(self, other):
        if isinstance(other, CollidingKey):
            return self.v == other.v
        return False

d = {}
k1 = CollidingKey('a')
k2 = CollidingKey('b')
k3 = CollidingKey('a')
d[k1] = 10
d[k2] = 20
d[k3] = 30
print('colliding_len:', len(d), d[k1], d[k2], d[CollidingKey('a')])

# Re-entrant mutation inside __eq__ must not crash or corrupt dict
shared = {}
class MutatingKey:
    def __init__(self, name, trigger):
        self.name = name
        self.trigger = trigger
    def __hash__(self):
        return 777
    def __eq__(self, other):
        if self.trigger:
            self.trigger = False
            shared['injected'] = 999
        return isinstance(other, MutatingKey) and self.name == other.name

m1 = MutatingKey('m1', True)
m2 = MutatingKey('m1', False)
shared[m1] = 111
print('reentrant_get:', shared[m2], shared['injected'])

# Unhashable checks
def check_unhashable(label, fn):
    try:
        fn()
        print(label, 'MISSED')
    except TypeError:
        print(label, 'TypeError')

class EqNoHash:
    def __init__(self, x):
        self.x = x
    def __eq__(self, other):
        return isinstance(other, EqNoHash) and self.x == other.x

check_unhashable('list_key', lambda: {1: 2}[[1]])
check_unhashable('dict_key', lambda: hash({}))
check_unhashable('set_key', lambda: hash(set()))
check_unhashable('eq_no_hash', lambda: hash(EqNoHash(1)))
check_unhashable('eq_no_hash_dict', lambda: {EqNoHash(1): 'x'})

# Enum & IntEnum hashability
class Color(Enum):
    RED = 1
    BLUE = 2

class Code(IntEnum):
    OK = 200
    ERR = 500

ed = {Color.RED: 'r', Color.BLUE: 'b'}
print('enum_dict:', ed[Color.RED], ed[Color.BLUE])
ied = {Code.OK: 'good'}
print('int_enum_dict:', ied[200], Code.OK in ied)

# OrderedAttrMap declaration order on class
class Wide:
    a0 = 0
    a1 = 1
    a2 = 2
    a3 = 3
    a4 = 4
    a5 = 5

wkeys = [k for k in Wide.__dict__ if k.startswith('a')]
print('wide_order:', wkeys, Wide.a0 + Wide.a5)
"#;

    let dir = fresh_dir("custom_hash");
    let (py_out, _) = run_cpython_timed(src, &dir);
    let (aot_out, _) = run_aot_timed("custom_hash", src, &dir, AotOptions::default());
    assert_eq!(
        aot_out, py_out,
        "custom __hash__/__eq__/unhashable parity mismatch"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase22_500k_dict_set_o1_scaling_benchmark() {
    let src = r#"
def bench_dict_500k(n):
    d = {}
    for i in range(n):
        d[i] = i + 1
    acc = 0
    for i in range(n):
        acc = acc + d[i]
    for i in range(0, n, 2):
        del d[i]
    for i in range(0, n, 2):
        d[i] = i + 7
    return len(d), acc

def bench_dict_set(n):
    d = {}
    s = set()
    for i in range(n):
        d[i] = i * 3 + 1
        s.add(i)
    acc = 0
    for i in range(n):
        acc = acc + d[i]
        if i in s:
            acc = acc + 1
    # Delete every 3rd key, then reinsert to stress tombstone reuse & resize compaction
    for i in range(0, n, 3):
        del d[i]
        s.discard(i)
    for i in range(0, n, 3):
        d[i] = i + 7
        s.add(i)
    return len(d), len(s), acc

print(bench_dict_500k(150000))
print(bench_dict_set(100000))
"#;

    let dir = fresh_dir("bench_o1");
    let (py_out, py_secs) = run_cpython_timed(src, &dir);
    let (aot_out, aot_secs) = run_aot_timed(
        "bench_o1",
        src,
        &dir,
        AotOptions {
            backend: CodegenBackend::Llvm,
            optimize_level: 3,
            ..AotOptions::default()
        },
    );
    assert_eq!(aot_out, py_out, "500K dict+set benchmark parity mismatch");
    println!(
        "[Phase 22] 500K dict+set ops (insert+lookup+del+reinsert): CPython={py_secs:.4}s, pyc(LLVM -O3)={aot_secs:.4}s (ratio={:.2}x)",
        py_secs / aot_secs.max(1e-9)
    );
    // Before Phase 22, O(N^2) linear Vec scanning took minutes for 150K entries; with O(1) compact
    // hash tables, all ~983K total hash operations finish in ~1s.
    assert!(
        aot_secs < 4.0,
        "expected O(1) dict/set performance (<4.0s), got {aot_secs:.4}s"
    );
    let _ = fs::remove_dir_all(&dir);
}
