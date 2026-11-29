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
        "pyc_grand_phase8_{}_{}_{name}",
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
        "[{name}] stdout mismatch vs /usr/bin/python3.14!\n--- pyc ---\n{pyc_out}\n--- python3.14 ---\n{py_out}"
    );
}

#[test]
fn phase8_generators_lazy_genexps_and_send_throw_close() {
    let src = r#"
def fib():
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b

# True lazy generator expression chained over an INFINITE generator!
even_sq = (x * x for x in fib() if x % 2 == 0)
first_six = [next(even_sq) for _ in range(6)]
print("even_sq:", first_six)

# Bidirectional .send(), .throw(), .close(), and StopIteration.value
log = []
def accumulator(init):
    total = init
    try:
        while True:
            try:
                x = yield total
            except ValueError as e:
                log.append("caught:" + str(e))
                x = 100
            if x is None:
                return total * 10
            total += x
    finally:
        log.append("closed:" + str(total))

g = accumulator(5)
print("start:", next(g))
print("send 10:", g.send(10))
print("throw:", g.throw(ValueError("bad")))
try:
    g.send(None)
except StopIteration as stop:
    print("stop_val:", stop.value)
print("log1:", log)

# Explicit .close() triggers finally block
g2 = accumulator(1)
print("g2 start:", next(g2))
print("g2 send 3:", g2.send(3))
g2.close()
print("log2:", log)

# Generator capturing closure variable
def make_scaled(factor):
    def gen(n):
        for i in range(n):
            yield i * factor
    return gen

print("closure_gen:", list(make_scaled(7)(5)))
"#;
    assert_diff_matches("generators_send_throw_close", src);
}

#[test]
fn phase8_yield_from_delegation_and_return_values() {
    let src = r#"
def leaf(tag):
    acc = 0
    try:
        x = yield f"{tag}:ready"
        acc += x
        y = yield f"{tag}:got:{x}"
        acc += y
    except ValueError as e:
        z = yield f"{tag}:recovered:{e}"
        acc += z
    return f"{tag}:sum={acc}"

def middle(tag):
    yield f"mid_enter:{tag}"
    res = yield from leaf(tag)
    yield f"mid_got:{res}"
    yield from [10, 20]
    return res + "!"

def outer():
    r1 = yield from middle("A")
    r2 = yield from range(3)
    return (r1, r2)

g = outer()
print(next(g))
print(next(g))
print(g.send(7))
print(g.throw(ValueError("boom")))
print(g.send(5))
print(next(g))
print(next(g))
print(next(g))
print(next(g))
print(next(g))
try:
    next(g)
except StopIteration as e:
    print("final:", e.value)
"#;
    assert_diff_matches("yield_from_delegation", src);
}

#[test]
fn phase8_async_await_gather_async_for_and_async_with() {
    let src = r#"
import asyncio

trace = []

async def worker(name, steps):
    total = 0
    for i in range(steps):
        trace.append(f"{name}:{i}")
        total += i + 1
        await asyncio.sleep(0)
    return f"{name}={total}"

class AsyncRes:
    def __init__(self, label, suppress=False):
        self.label = label
        self.suppress = suppress

    async def __aenter__(self):
        await asyncio.sleep(0)
        trace.append("aenter:" + self.label)
        return self.label.upper()

    async def __aexit__(self, exc_type, exc, tb):
        await asyncio.sleep(0)
        trace.append("aexit:" + self.label + ":" + str(exc is not None))
        return self.suppress

async def async_counter(n):
    for i in range(n):
        await asyncio.sleep(0)
        yield i * 3

async def main():
    # Concurrent gather + create_task
    t = asyncio.create_task(worker("T", 2))
    res = await asyncio.gather(worker("A", 3), worker("B", 3))
    t_res = await t
    print("gather:", res, "task:", t_res, "done:", t.done(), "result:", t.result())

    # async with (normal and exception-suppressing)
    async with AsyncRes("r1") as v:
        trace.append("body:" + v)
    async with AsyncRes("r2", suppress=True) as v2:
        trace.append("body2:" + v2)
        raise ValueError("ignored")

    # async for + async list comprehension
    items = []
    async for x in async_counter(4):
        items.append(x)
    comp = [x + 1 async for x in async_counter(4)]
    print("async_for:", items, "async_comp:", comp)
    return len(trace)

n = asyncio.run(main())
print("trace_len:", n)
print("trace:", trace)
"#;
    assert_diff_matches("async_await_gather_for_with", src);
}

#[test]
fn phase8_except_star_exception_group_and_contextvars() {
    let src = r#"
import asyncio
import contextvars

# 1. PEP 654 ExceptionGroup + nested try ... except*
caught = []
try:
    try:
        raise ExceptionGroup("batch", [
            ValueError("v1"),
            TypeError("t1"),
            ExceptionGroup("nested", [ValueError("v2"), KeyError("k1")]),
        ])
    except* ValueError as eg:
        caught.append(("V", eg.message, len(eg.exceptions)))
    except* TypeError as eg:
        caught.append(("T", eg.message, len(eg.exceptions)))
except ExceptionGroup as rem:
    caught.append(("REM", rem.message, len(rem.exceptions)))

print("caught:", caught)

# 2. Plain exception caught by except* wraps in single-item ExceptionGroup
try:
    raise ValueError("solo")
except* ValueError as eg:
    print("solo:", isinstance(eg, ExceptionGroup), len(eg.exceptions), str(eg.exceptions[0]))

# 3. .split() and .subgroup()
eg0 = ExceptionGroup("top", [ValueError("a"), TypeError("b"), ValueError("c")])
m, r = eg0.split(ValueError)
print("split:", len(m.exceptions), len(r.exceptions), str(eg0))
sub = eg0.subgroup(TypeError)
print("subgroup:", len(sub.exceptions), str(sub.exceptions[0]))

# 4. PEP 567 contextvars + per-task isolation in asyncio.gather
req_id = contextvars.ContextVar("req_id", default="default")
print("init:", req_id.name, req_id.get())
tok = req_id.set("main-1")
print("after_set:", req_id.get())

ctx = contextvars.copy_context()
def inside(val):
    before = req_id.get()
    req_id.set(val)
    return (before, req_id.get())

print("ctx_run:", ctx.run(inside, "isolated"))
print("after_ctx_run:", req_id.get())
req_id.reset(tok)
print("after_reset:", req_id.get())

async def task_ctx(label):
    req_id.set(label)
    await asyncio.sleep(0)
    v1 = req_id.get()
    await asyncio.sleep(0)
    v2 = req_id.get()
    return (v1, v2)

async def run_ctx_tasks():
    req_id.set("parent")
    res = await asyncio.gather(task_ctx("T1"), task_ctx("T2"))
    return (res, req_id.get())

print("async_ctx:", asyncio.run(run_ctx_tasks()))
"#;
    assert_diff_matches("except_star_and_contextvars", src);
}
