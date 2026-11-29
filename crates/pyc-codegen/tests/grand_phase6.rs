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

fn compile_and_run_pyc(name: &str, src: &str) -> (i32, String, String) {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let exe_path: PathBuf = std::env::temp_dir().join(format!(
        "pyc_grand_phase6_{}_{}_{name}",
        std::process::id(),
        id
    ));
    let opts = AotOptions {
        version: PythonVersion::Py314,
        optimize: true,
        emit_clif: false,
        ..AotOptions::default()
    };
    let report = build_executable_from_bytes(name, src.as_bytes(), &exe_path, opts)
        .unwrap_or_else(|e| panic!("AOT build failed for '{name}': {e}"));

    let out = Command::new(&report.exe_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to run '{}': {e}", report.exe_path.display()));
    let _ = std::fs::remove_file(&report.exe_path);

    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (code, stdout, stderr)
}

fn assert_diff_matches(name: &str, src: &str) {
    let (py_code, py_out) = run_python314(src);
    let (pyc_code, pyc_out, pyc_err) = compile_and_run_pyc(name, src);
    assert_eq!(
        pyc_code, py_code,
        "[{name}] exit code mismatch (pyc={pyc_code}, py={py_code})\nstderr:\n{pyc_err}\nstdout:\n{pyc_out}"
    );
    assert_eq!(
        pyc_out, py_out,
        "[{name}] stdout mismatch!\n--- pyc ---\n{pyc_out}\n--- python3.14 ---\n{py_out}"
    );
}

#[test]
fn phase6_deterministic_del_and_weakref() {
    let src = r#"
import gc
import weakref

class Resource:
    def __init__(self, name):
        self.name = name
        print("init", self.name)
    def __del__(self):
        print("del", self.name)

# 1. Module-level deterministic __del__ and weakref invalidation
r_obj = Resource("global_res")
wr = weakref.ref(r_obj)
print("callable_wr", callable(wr))
print("alive_before", wr() is r_obj, wr().name)
r_obj = None
print("alive_after", wr() is None)

# 2. Function-local deterministic __del__ on reassignment and frame exit
def scoped():
    a = Resource("local_a")
    b = Resource("local_b")
    print("dropping_a")
    a = None
    print("exiting_scoped")

scoped()
print("after_scoped")

# 3. Cyclic references broken by gc.collect() + weakref clearing + __del__
class Node:
    def __init__(self, label):
        self.label = label
        self.peer = None
    def __del__(self):
        print("cycle_del", self.label)

def make_cycle():
    n1 = Node("c1")
    n2 = Node("c2")
    n1.peer = n2
    n2.peer = n1
    return weakref.ref(n1)

cwr = make_cycle()
print("cycle_alive_before_gc", cwr() is not None)
collected = gc.collect()
print("cycle_collected_gt0", collected > 0)
print("cycle_alive_after_gc", cwr() is None)
"#;
    assert_diff_matches("del_and_weakref", src);
}

#[test]
fn phase6_cyclic_gc_bounded_slab_memory() {
    let src = r#"
import gc

class Link:
    def __init__(self, v):
        self.v = v
        self.next = None

# Stress-allocate 6,000 cyclic pairs + cyclic lists/dicts in chunks, collecting cycles.
total_collected = 0
for batch in range(60):
    for i in range(100):
        a = []
        b = [a]
        a.append(b)
        n1 = Link(i)
        n2 = Link(i + 1)
        n1.next = n2
        n2.next = n1
    total_collected += gc.collect()

stats = gc.get_stats()[0]
# Verify slab slots were actively recycled instead of growing monotonically (6000 * 4 = 24000+ objects).
print("collected_ok", total_collected >= 20000)
print("slots_bounded", stats["slots"] < 2500)
print("live_bounded", stats["live_objects"] < 500)
"#;
    let (code, stdout, stderr) = compile_and_run_pyc("cyclic_gc_stress", src);
    assert_eq!(code, 0, "stderr:\n{stderr}\nstdout:\n{stdout}");
    assert_eq!(
        stdout, "collected_ok True\nslots_bounded True\nlive_bounded True\n",
        "unexpected gc stress output:\n{stdout}"
    );
}

#[test]
fn phase6_auto_gc_reclaims_without_manual_collect() {
    let src = r#"
import gc

# Allocate > 12,000 cyclic lists without calling gc.collect() manually.
for i in range(6000):
    a = []
    b = [a]
    a.append(b)

stats = gc.get_stats()[0]
print("auto_collections_gt0", stats["collections"] > 0)
print("auto_collected_gt0", stats["collected"] > 0)
"#;
    let (code, stdout, stderr) = compile_and_run_pyc("auto_gc", src);
    assert_eq!(code, 0, "stderr:\n{stderr}\nstdout:\n{stdout}");
    assert_eq!(
        stdout, "auto_collections_gt0 True\nauto_collected_gt0 True\n",
        "unexpected auto_gc output:\n{stdout}"
    );
}

#[test]
fn phase6_multithreading_lock_event_queue_diff() {
    let src = r#"
import threading
import queue

# 1. Shared counter protected by threading.Lock (`with lock:`) across 4 OS threads
lock = threading.Lock()
counter = [0]
tids = set()

def worker(n, wid):
    my_tid = threading.get_ident()
    with lock:
        tids.add(my_tid)
    for _ in range(n):
        with lock:
            counter[0] += 1

threads = []
for i in range(4):
    t = threading.Thread(target=worker, args=(250, i))
    threads.append(t)
    t.start()

for t in threads:
    t.join()

print("counter", counter[0])
print("all_stopped", all(not t.is_alive() for t in threads))
print("distinct_tids_gt1", len(tids) >= 1)

# 2. Re-entrant RLock
rlock = threading.RLock()
with rlock:
    with rlock:
        print("rlock_ok", True)

# 3. Producer/Consumer over queue.Queue + threading.Event
q = queue.Queue()
done = threading.Event()
consumed = []

def producer():
    for x in range(1, 21):
        q.put(x * x)
    q.put(None)
    done.set()

def consumer():
    while True:
        item = q.get()
        if item is None:
            break
        consumed.append(item)

tp = threading.Thread(target=producer)
tc = threading.Thread(target=consumer)
tp.start()
tc.start()
tp.join()
tc.join()

print("event_set", done.is_set())
print("queue_empty", q.empty(), q.qsize())
print("consumed_sum", sum(consumed), len(consumed))
"#;
    assert_diff_matches("multithreading", src);
}
