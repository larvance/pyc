//! Phase 31 Grand Verification Suite — Event-Driven `select` / `selectors` (`epoll`/`poll`),
//! Pure-Rust TLS (`ssl` via `rustls` + `webpki-roots`), and Full Event-Driven `asyncio`
//! (50-client TCP echo, concurrent TLS loopback streams, `TaskGroup` + PEP 654 `except*`,
//! `wait_for`/`wait`/`shield`/`timeout`, `Queue`/`Lock`/`Event`/`Semaphore`, `to_thread`,
//! and `create_subprocess_exec`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, CodegenBackend, build_executable_from_bytes};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase31_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

fn generate_test_pki(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let ca_key = dir.join("ca.key");
    let ca_cert = dir.join("ca.crt");
    let srv_key = dir.join("server.key");
    let srv_csr = dir.join("server.csr");
    let srv_cert = dir.join("server.crt");
    let ext_file = dir.join("server.ext");

    let run_ssl = |args: &[&str]| {
        let out = Command::new("/usr/bin/openssl")
            .args(args)
            .current_dir(dir)
            .output()
            .unwrap_or_else(|e| panic!("failed to run /usr/bin/openssl: {e}"));
        assert!(
            out.status.success(),
            "openssl {:?} failed:\n{}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };

    // 1. Generate Root CA (basicConstraints=CA:TRUE)
    run_ssl(&[
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        "ca.key",
        "-out",
        "ca.crt",
        "-days",
        "1",
        "-subj",
        "/CN=pyc-test-ca",
        "-addext",
        "basicConstraints=critical,CA:TRUE",
        "-addext",
        "keyUsage=critical,keyCertSign,cRLSign",
    ]);

    // 2. Generate Server CSR + key
    run_ssl(&[
        "req",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        "server.key",
        "-out",
        "server.csr",
        "-subj",
        "/CN=localhost",
    ]);

    // 3. Sign Server leaf cert with Root CA (CA:FALSE, serverAuth, SAN)
    let _ = fs::write(
        &ext_file,
        "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:localhost,IP:127.0.0.1\n",
    );
    run_ssl(&[
        "x509",
        "-req",
        "-in",
        "server.csr",
        "-CA",
        "ca.crt",
        "-CAkey",
        "ca.key",
        "-CAcreateserial",
        "-out",
        "server.crt",
        "-days",
        "1",
        "-extfile",
        "server.ext",
    ]);
    let _ = (ca_key, srv_csr);
    (ca_cert, srv_cert, srv_key)
}

fn run_cpython(src: &str, cwd: &Path) -> String {
    let out = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(src)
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
    let py_out = run_cpython(src, cwd);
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
fn phase31_select_and_selectors_parity() {
    let dir = fresh_dir("select_selectors");
    let src = r#"
import select
import selectors
import socket

# 1. select.select on socketpair
a, b = socket.socketpair()
a.setblocking(False)
b.setblocking(False)
r0, w0, x0 = select.select([a], [b], [], 0.01)
print("select_init:", len(r0), len(w0), len(x0), b in w0)
b.sendall(b"ping-select")
r1, _, _ = select.select([a], [], [], 1.0)
print("select_ready:", len(r1), a in r1, a.recv(64))

# 2. select.poll
p = select.poll()
p.register(a, select.POLLIN)
print("poll_empty:", len(p.poll(5)))
b.sendall(b"poll-msg")
ev = p.poll(1000)
print("poll_ready:", len(ev), ev[0][0] == a.fileno(), (ev[0][1] & select.POLLIN) != 0, a.recv(64))
p.unregister(a)

# 3. select.epoll (Linux)
ep = select.epoll()
ep.register(a, select.EPOLLIN)
b.sendall(b"epoll-msg")
eev = ep.poll(1.0)
print("epoll_ready:", len(eev), eev[0][0] == a.fileno(), (eev[0][1] & select.EPOLLIN) != 0, a.recv(64))
ep.unregister(a)
ep.close()

# 4. selectors.DefaultSelector + PollSelector + SelectSelector
for cls_name, cls in [
    ("Default", selectors.DefaultSelector),
    ("Poll", selectors.PollSelector),
    ("Select", selectors.SelectSelector),
]:
    with cls() as sel:
        key = sel.register(a, selectors.EVENT_READ, data="chan-a")
        dup_err = False
        try:
            sel.register(a, selectors.EVENT_READ)
        except KeyError:
            dup_err = True
        b.sendall(b"sel-" + cls_name.encode())
        ready = sel.select(timeout=1.0)
        got = b""
        got_data = None
        for k, mask in ready:
            if mask & selectors.EVENT_READ:
                got = k.fileobj.recv(64)
                got_data = k.data
        key2 = sel.modify(a, selectors.EVENT_READ | selectors.EVENT_WRITE, data="chan-a2")
        k_lookup = sel.get_key(a)
        unreg = sel.unregister(a)
        miss_err = False
        try:
            sel.get_key(a)
        except KeyError:
            miss_err = True
        print(cls_name, dup_err, got_data, got, key2.data, k_lookup.events, unreg.data, miss_err)

a.close()
b.close()
"#;
    assert_dual_backend_parity("select_selectors", src, &dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase31_pure_rust_ssl_tls_parity() {
    let dir = fresh_dir("ssl_tls");
    let (ca_path, cert_path, key_path) = generate_test_pki(&dir);
    let ca_s = ca_path.display().to_string();
    let cert_s = cert_path.display().to_string();
    let key_s = key_path.display().to_string();

    let src = format!(
        r#"
import socket
import ssl
import threading

CA_CERT = {ca_s:?}
CERT = {cert_s:?}
KEY = {key_s:?}

# Verify exception hierarchy
print("exc_hier:", issubclass(ssl.SSLCertVerificationError, ssl.SSLError), issubclass(ssl.SSLError, OSError))

srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
srv_ctx.load_cert_chain(certfile=CERT, keyfile=KEY)
srv_ctx.set_alpn_protocols(["h2", "http/1.1"])

def run_tls_server(srv_sock, count):
    for _ in range(count):
        conn, _ = srv_sock.accept()
        try:
            tls_conn = srv_ctx.wrap_socket(conn, server_side=True)
            data = tls_conn.recv(1024)
            if data:
                tls_conn.sendall(b"TLS-ECHO:" + data)
            tls_conn.close()
        except Exception:
            try:
                conn.close()
            except Exception:
                pass

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 0))
port = srv.getsockname()[1]
srv.listen(8)

t = threading.Thread(target=run_tls_server, args=(srv, 3))
t.start()

# 1. Verified TLS 1.3 handshake with custom Root CA + signed leaf + SNI + ALPN
cli_ctx = ssl.create_default_context(cafile=CA_CERT)
cli_ctx.set_alpn_protocols(["h2", "http/1.1"])
raw1 = socket.create_connection(("127.0.0.1", port))
s1 = cli_ctx.wrap_socket(raw1, server_hostname="localhost")
s1.sendall(b"hello-rustls")
resp1 = s1.recv(1024)
print("verified:", resp1, s1.version(), s1.selected_alpn_protocol(), len(s1.cipher()))
s1.close()

# 2. Untrusted CA MUST fail verification with SSLCertVerificationError
strict_ctx = ssl.create_default_context()
raw2 = socket.create_connection(("127.0.0.1", port))
cert_err_caught = False
try:
    s2 = strict_ctx.wrap_socket(raw2, server_hostname="localhost")
    s2.close()
except ssl.SSLCertVerificationError:
    cert_err_caught = True
finally:
    try:
        raw2.close()
    except Exception:
        pass
print("untrusted_rejected:", cert_err_caught)

# 3. Explicit CERT_NONE bypass (with check_hostname = False)
noverify_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
noverify_ctx.check_hostname = False
noverify_ctx.verify_mode = ssl.CERT_NONE
raw3 = socket.create_connection(("127.0.0.1", port))
s3 = noverify_ctx.wrap_socket(raw3, server_hostname="localhost")
s3.sendall(b"noverify-ok")
resp3 = s3.recv(1024)
print("noverify:", resp3, s3.version())
s3.close()

t.join()
srv.close()
"#
    );

    assert_dual_backend_parity("ssl_tls", &src, &dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase31_asyncio_50_concurrent_tcp_and_tls_echo_parity() {
    let dir = fresh_dir("asyncio_net");
    let (ca_path, cert_path, key_path) = generate_test_pki(&dir);
    let ca_s = ca_path.display().to_string();
    let cert_s = cert_path.display().to_string();
    let key_s = key_path.display().to_string();

    let src = format!(
        r#"
import asyncio
import ssl

CA_CERT = {ca_s:?}
CERT = {cert_s:?}
KEY = {key_s:?}

async def handle_echo(reader, writer):
    try:
        line = await reader.readline()
        if line:
            writer.write(b"ECHO:" + line)
            await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()

async def tcp_client(port, idx):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    msg = f"client-{{idx:02d}}\n".encode()
    writer.write(msg)
    await writer.drain()
    reply = await reader.readline()
    writer.close()
    await writer.wait_closed()
    return reply.decode().strip()

async def tls_client(port, cli_ctx, idx):
    reader, writer = await asyncio.open_connection(
        "127.0.0.1", port, ssl=cli_ctx, server_hostname="localhost"
    )
    ssl_obj = writer.get_extra_info("ssl_object")
    alpn = ssl_obj.selected_alpn_protocol()
    ver = ssl_obj.version()
    msg = f"tls-{{idx:02d}}\n".encode()
    writer.write(msg)
    await writer.drain()
    reply = await reader.readline()
    writer.close()
    await writer.wait_closed()
    return (reply.decode().strip(), ver, alpn)

async def main():
    # Part A: 50 concurrent TCP clients on single event-driven epoll server!
    server = await asyncio.start_server(handle_echo, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        results = await asyncio.gather(*[tcp_client(port, i) for i in range(50)])
    print("tcp_count:", len(results))
    print("tcp_first_last:", results[0], results[24], results[49])
    print("tcp_all_ok:", results == [f"ECHO:client-{{i:02d}}" for i in range(50)])

    # Part B: Concurrent TLS loopback start_server + open_connection on the SAME event loop!
    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(certfile=CERT, keyfile=KEY)
    srv_ctx.set_alpn_protocols(["h2", "http/1.1"])

    cli_ctx = ssl.create_default_context(cafile=CA_CERT)
    cli_ctx.set_alpn_protocols(["h2", "http/1.1"])

    tls_server = await asyncio.start_server(handle_echo, "127.0.0.1", 0, ssl=srv_ctx)
    tls_port = tls_server.sockets[0].getsockname()[1]
    async with tls_server:
        tls_results = await asyncio.gather(*[tls_client(tls_port, cli_ctx, i) for i in range(8)])
    print("tls_count:", len(tls_results))
    print("tls_sample:", tls_results[0], tls_results[7])
    print("tls_all_ok:", tls_results == [(f"ECHO:tls-{{i:02d}}", "TLSv1.3", "h2") for i in range(8)])

asyncio.run(main())
"#
    );

    assert_dual_backend_parity("asyncio_50_tcp_tls", &src, &dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase31_asyncio_taskgroup_combinators_sync_threads_and_subprocess_parity() {
    let dir = fresh_dir("asyncio_full");
    let src = r#"
import asyncio
import contextvars

ctx_var = contextvars.ContextVar("req_id", default="none")

async def main():
    # 1. TaskGroup normal execution + task naming
    async def double_task(x):
        await asyncio.sleep(0.005)
        return x * 2

    async with asyncio.TaskGroup() as tg:
        t1 = tg.create_task(double_task(10), name="dbl-10")
        t2 = tg.create_task(double_task(21), name="dbl-21")
    print("tg_ok:", t1.result(), t2.result(), t1.get_name(), t2.get_name())

    # 2. TaskGroup sibling cancellation + PEP 654 ExceptionGroup / except*
    sibling_cleaned = False
    async def sleeper_sibling():
        nonlocal sibling_cleaned
        try:
            await asyncio.sleep(10.0)
        finally:
            sibling_cleaned = True

    async def boom_task():
        await asyncio.sleep(0.01)
        raise ValueError("boom-tg")

    caught_vals = []
    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(sleeper_sibling())
            tg.create_task(boom_task())
    except* ValueError as eg:
        caught_vals = [str(e) for e in eg.exceptions]
    print("tg_err:", caught_vals, "sibling_cleaned:", sibling_cleaned)

    # 3. wait_for (success & TimeoutError) + asyncio.timeout
    async def slow_op():
        await asyncio.sleep(5.0)
        return "never"

    fast_v = await asyncio.wait_for(double_task(7), timeout=1.0)
    wf_timed_out = False
    try:
        await asyncio.wait_for(slow_op(), timeout=0.02)
    except TimeoutError:
        wf_timed_out = True

    ctx_timed_out = False
    try:
        async with asyncio.timeout(0.02):
            await asyncio.sleep(5.0)
    except TimeoutError:
        ctx_timed_out = True
    print("timeouts:", fast_v, wf_timed_out, ctx_timed_out)

    # 4. wait(FIRST_COMPLETED) + shield + gather(return_exceptions=True)
    async def fast_w():
        await asyncio.sleep(0.01)
        return "fast"

    async def slow_w():
        await asyncio.sleep(0.2)
        return "slow"

    tf = asyncio.create_task(fast_w())
    ts = asyncio.create_task(slow_w())
    done, pending = await asyncio.wait({tf, ts}, return_when=asyncio.FIRST_COMPLETED)
    done_res = [t.result() for t in done]
    for p in pending:
        p.cancel()
    for p in pending:
        try:
            await p
        except asyncio.CancelledError:
            pass

    shield_done = False
    async def protected():
        nonlocal shield_done
        await asyncio.sleep(0.02)
        shield_done = True
        return "safe"

    inner_t = asyncio.create_task(protected())
    shielded = asyncio.shield(inner_t)
    shielded.cancel()
    outer_cancelled = False
    try:
        await shielded
    except asyncio.CancelledError:
        outer_cancelled = True
    inner_res = await inner_t

    async def fail_one():
        raise KeyError("k1")

    g_res = await asyncio.gather(double_task(3), fail_one(), return_exceptions=True)
    print("wait_shield_gather:", done_res, outer_cancelled, shield_done, inner_res, g_res[0], isinstance(g_res[1], KeyError))

    # 5. Queue + Lock + Event + Semaphore + BoundedSemaphore
    q = asyncio.Queue(maxsize=2)
    consumed = []
    ready_ev = asyncio.Event()

    async def producer():
        ready_ev.set()
        for item in [1, 2, 3, 4]:
            await q.put(item)

    async def consumer():
        await ready_ev.wait()
        for _ in range(4):
            v = await q.get()
            consumed.append(v * 10)
            q.task_done()

    await asyncio.gather(producer(), consumer())
    await q.join()

    lock = asyncio.Lock()
    sem = asyncio.Semaphore(2)
    bsem = asyncio.BoundedSemaphore(1)
    bsem_err = False
    try:
        bsem.release()
    except ValueError:
        bsem_err = True

    shared = 0
    async def guarded_inc():
        nonlocal shared
        async with sem:
            async with lock:
                cur = shared
                await asyncio.sleep(0)
                shared = cur + 1

    await asyncio.gather(*[guarded_inc() for _ in range(10)])
    print("sync:", consumed, shared, lock.locked(), bsem_err)

    # 6. to_thread + run_in_executor
    def blocking_work(a, b, mult=1):
        return (a + b) * mult

    r_thread = await asyncio.to_thread(blocking_work, 15, 27, mult=2)
    loop = asyncio.get_running_loop()
    r_exec = await loop.run_in_executor(None, blocking_work, 100, 23)
    print("threads:", r_thread, r_exec)

    # 7. create_subprocess_exec + create_subprocess_shell
    p1 = await asyncio.create_subprocess_exec(
        "/bin/cat",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out1, err1 = await p1.communicate(b"hello-async-proc\n")
    p2 = await asyncio.create_subprocess_shell(
        "echo shell-ok-42",
        stdout=asyncio.subprocess.PIPE,
    )
    out2, _ = await p2.communicate()
    print("subproc:", p1.returncode, out1, err1, p2.returncode, out2.strip())

    # 8. call_soon / call_later / TimerHandle.cancel + contextvars isolation
    cb_log = []
    loop.call_soon(cb_log.append, "soon")
    h_cancel = loop.call_later(0.01, cb_log.append, "never")
    h_cancel.cancel()
    ev_done = asyncio.Event()
    def mark_later():
        cb_log.append("later")
        ev_done.set()
    loop.call_later(0.01, mark_later)
    await ev_done.wait()

    async def ctx_worker(tag):
        ctx_var.set(tag)
        await asyncio.sleep(0.005)
        return ctx_var.get()

    ctx_res = await asyncio.gather(ctx_worker("req-A"), ctx_worker("req-B"))
    print("cbs_ctx:", cb_log, h_cancel.cancelled(), ctx_res, ctx_var.get())

asyncio.run(main())
"#;
    assert_dual_backend_parity("asyncio_full", src, &dir);
    let _ = fs::remove_dir_all(&dir);
}
