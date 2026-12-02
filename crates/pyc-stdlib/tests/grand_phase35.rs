//! Phase 35 Grand Verification Suite — Web, Networking, Data Protocols, `importlib` (PEP 451/420),
//! `zipimport`, `importlib.resources` (filesystem + zip + `pyc_bundle`), and `importlib.metadata`.
//!
//! Verifies exact CPython 3.14 parity on BOTH Cranelift and LLVM `-O3` for:
//! - `http` (`HTTPStatus`), `http.client` (`HTTPConnection`, keep-alive, chunked decoding),
//!   `http.server` (`ThreadingHTTPServer`, subclassable `BaseHTTPRequestHandler`),
//!   `urllib.{parse, error, request}` (GET/POST, redirects, `HTTPError`, `file://`)
//! - `email` (MIME multipart, folded headers, base64 & quoted-printable decoding),
//!   `xml.etree.ElementTree` (namespaces, XPath predicates, `tostring`, `ParseError`),
//!   `html` & subclassed `html.parser.HTMLParser`, `ipaddress` (IPv4/IPv6 + networks + interfaces),
//!   `uuid` (`uuid3`/`uuid4`/`uuid5`/`uuid7`), `secrets`, and `hmac`
//! - `types`, PEP 451 `sys.meta_path` custom finder/loader, `importlib.util.spec_from_file_location`,
//!   `importlib.reload`, PEP 420 split multi-directory namespace packages, `zipimport`,
//!   `importlib.resources` (filesystem, `.zip`, and embedded `pyc_bundle` assets), and
//!   `importlib.metadata` (PEP 503 normalization, `METADATA`, `entry_points.txt`, `EntryPoint.load`)

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, BundledAsset, CodegenBackend, build_executable_from_bytes};
use pyc_linker::{LinkOptions, build_project_executable};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase35_{tag}_{}_{n}", std::process::id()));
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
    let llvm_out = run_aot(tag, src, cwd, CodegenBackend::Llvm);
    assert_eq!(
        clif_out, py_out,
        "Cranelift mismatch for {tag}:\n--- CPython 3.14 ---\n{py_out}\n--- Cranelift ---\n{clif_out}"
    );
    assert_eq!(
        llvm_out, py_out,
        "LLVM -O3 mismatch for {tag}:\n--- CPython 3.14 ---\n{py_out}\n--- LLVM -O3 ---\n{llvm_out}"
    );
}

#[test]
fn phase35_http_server_client_and_urllib_parity() {
    let dir = fresh_dir("http_urllib");
    let src = r#"
import os
import threading
import http
import http.client
import http.server
import urllib.parse
import urllib.request
import urllib.error

print("status:", int(http.HTTPStatus.OK), http.HTTPStatus.OK.phrase, http.HTTPStatus.NOT_FOUND.is_client_error)

# urllib.parse tests
u = urllib.parse.urlparse("https://user:pass@Example.COM:8443/a/b;p=1?k=hello+world&k=2#frag")
print("urlparse:", u.scheme, u.hostname, u.port, u.username, u.password, u.path, u.params, u.query, u.fragment)
print("urlunparse:", urllib.parse.urlunparse(u))
print("urljoin:", urllib.parse.urljoin("https://example.com/a/b/c.html", "../d/e.html?x=1"))
print("quote:", urllib.parse.quote("a b/c?d"), urllib.parse.quote_plus("a b/c?d"))
print("unquote:", urllib.parse.unquote("a%20b%2Fc"), urllib.parse.unquote_plus("a+b%21"))
qs = urllib.parse.urlencode([("k", "hello world"), ("n", "1"), ("n", "2")])
print("urlencode:", qs)
print("parse_qs:", sorted(urllib.parse.parse_qs(qs).items()))
print("parse_qsl:", urllib.parse.parse_qsl(qs))

class DemoHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/hello":
            body = b"hello from server"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Custom", "pyc-test")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/second":
            body = b"keepalive-second"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/chunked":
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"5\r\nhello\r\n1\r\n \r\n7\r\nchunked\r\n0\r\n\r\n")
        elif self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/hello")
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            body = b"not found here"
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length)
        tag = self.headers.get("X-Tag", "none").encode("utf-8")
        resp = tag + b":" + data
        self.send_response(201)
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
port = server.server_address[1]
t = threading.Thread(target=server.serve_forever, daemon=True)
t.start()

try:
    # 1. http.client keep-alive reuse + chunked + POST
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/hello")
    r1 = conn.getresponse()
    print("hc1:", r1.status, r1.reason, r1.getheader("X-Custom"), r1.read().decode("utf-8"))

    conn.request("GET", "/second")
    r2 = conn.getresponse()
    print("hc2:", r2.status, r2.read().decode("utf-8"))

    conn.request("GET", "/chunked")
    r3 = conn.getresponse()
    print("hc3:", r3.status, r3.read().decode("utf-8"))

    conn.request("POST", "/echo", body=b"payload-42", headers={"X-Tag": "ok"})
    r4 = conn.getresponse()
    print("hc4:", r4.status, r4.read().decode("utf-8"))
    conn.close()

    # 2. urllib.request GET, redirect, POST, HTTPError, file://
    base = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(base + "/redirect") as ur:
        print("url_redir:", ur.status, ur.geturl().endswith("/hello"), ur.read().decode("utf-8"))

    req = urllib.request.Request(base + "/echo", data=b"from-urllib", headers={"X-Tag": "req"})
    with urllib.request.urlopen(req) as ur2:
        print("url_post:", ur2.status, ur2.read().decode("utf-8"))

    try:
        urllib.request.urlopen(base + "/missing")
        print("url_404: unexpected success")
    except urllib.error.HTTPError as e:
        print("url_404:", e.code, isinstance(e, urllib.error.URLError), e.read().decode("utf-8"))

    fpath = os.path.join(os.getcwd(), "local_file_url.txt")
    with open(fpath, "wb") as f:
        f.write(b"file-scheme-ok")
    with urllib.request.urlopen("file://" + fpath) as uf:
        print("url_file:", uf.read().decode("utf-8"))
finally:
    server.shutdown()
    server.server_close()
    t.join(timeout=5)
"#;
    assert_dual_backend_parity("http_urllib", src, &dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase35_email_xml_html_ip_uuid_secrets_hmac_parity() {
    let dir = fresh_dir("web_data");
    let src = r#"
import email
import email.utils
import xml.etree.ElementTree as ET
import html
import html.parser
import ipaddress
import uuid
import secrets
import hmac
import hashlib

# 1. email (folded headers + MIME multipart + QP + base64)
raw_msg = (
    "From: Alice Smith <alice@example.com>\r\n"
    "To: bob@example.com\r\n"
    "Subject: Long folded\r\n"
    " subject line\r\n"
    "MIME-Version: 1.0\r\n"
    "Content-Type: multipart/mixed; boundary=\"BOUND123\"\r\n"
    "\r\n"
    "--BOUND123\r\n"
    "Content-Type: text/plain; charset=\"utf-8\"\r\n"
    "Content-Transfer-Encoding: quoted-printable\r\n"
    "\r\n"
    "Hello =3D world!\r\n"
    "--BOUND123\r\n"
    "Content-Type: application/octet-stream\r\n"
    "Content-Transfer-Encoding: base64\r\n"
    "\r\n"
    "cHljLWJhc2U2NC1kYXRh\r\n"
    "--BOUND123--\r\n"
)
msg = email.message_from_string(raw_msg)
print("email_hdr:", msg["Subject"], msg.is_multipart(), msg.get_content_type())
parts = msg.get_payload()
print("email_parts:", len(parts), parts[0].get_content_type(), parts[0].get_content_charset())
print("email_qp:", parts[0].get_payload(decode=True).decode("utf-8").strip())
print("email_b64:", parts[1].get_payload(decode=True).decode("utf-8"))
print("email_addr:", email.utils.parseaddr(msg["From"]), email.utils.formataddr(("Bob", "bob@example.com")))

# 2. xml.etree.ElementTree (namespaces + XPath + tostring + ParseError)
xml_doc = """<?xml version="1.0" encoding="UTF-8"?>
<root xmlns="http://example.com/ns" xmlns:app="http://example.com/app">
  <!-- a comment -->
  <item id="1"><app:name>alpha</app:name><val>10</val></item>
  <item id="2"><app:name>beta &amp; gamma</app:name><val><![CDATA[20 < 30]]></val></item>
</root>"""
root = ET.fromstring(xml_doc)
ns = {"d": "http://example.com/ns", "a": "http://example.com/app"}
print("xml_root:", root.tag, len(root))
names = [el.text for el in root.findall(".//a:name", ns)]
print("xml_names:", names)
item2 = root.find("d:item[@id='2']", ns)
print("xml_item2:", item2.get("id"), item2.findtext("d:val", namespaces=ns))
built = ET.Element("doc", version="1")
c1 = ET.SubElement(built, "entry")
c1.text = "a < b"
print("xml_tostring:", ET.tostring(built, encoding="unicode"))
try:
    ET.fromstring("<broken><unclosed></broken>")
    print("xml_err: unexpected")
except ET.ParseError:
    print("xml_err: caught")

# 3. html & subclassed html.parser.HTMLParser
esc = html.escape("<a href=\"x\">a & 'b'</a>")
print("html_esc:", esc, html.unescape(esc), html.unescape("&#65;&#x42;&copy;"))

class Collector(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.events = []
    def handle_starttag(self, tag, attrs):
        self.events.append(("start", tag, attrs))
    def handle_endtag(self, tag):
        self.events.append(("end", tag))
    def handle_data(self, data):
        if data.strip():
            self.events.append(("data", data.strip()))
    def handle_comment(self, data):
        self.events.append(("comment", data.strip()))

hp = Collector()
hp.feed('<div class="box" data-x="1&amp;2"><!-- note --><p>Hello &lt;world&gt;</p></div>')
hp.close()
print("html_events:", hp.events)

# 4. ipaddress (IPv4/IPv6 addresses, networks, subnets, interfaces)
a4 = ipaddress.ip_address("192.168.1.10")
a6 = ipaddress.ip_address("2001:0db8:0000:0000:0000:0000:0000:0001")
print("ip4:", str(a4), int(a4), a4.version, a4.is_private, str(a4 + 5))
print("ip6:", a6.compressed, a6.exploded, a6.version, len(a6.packed))
net4 = ipaddress.ip_network("10.0.0.0/29")
print("net4:", str(net4.network_address), str(net4.broadcast_address), net4.num_addresses, ipaddress.ip_address("10.0.0.3") in net4)
print("net4_subs:", [str(s) for s in net4.subnets(prefixlen_diff=1)])
print("net4_sup:", str(net4.supernet()), net4.subnet_of(ipaddress.ip_network("10.0.0.0/24")))
iface = ipaddress.ip_interface("192.168.1.5/24")
print("iface:", str(iface.ip), str(iface.network))

# 5. uuid (deterministic v3/v5 + random v4 + Python 3.14 RFC 9562 v7)
u3 = uuid.uuid3(uuid.NAMESPACE_DNS, "python.org")
u5 = uuid.uuid5(uuid.NAMESPACE_DNS, "python.org")
print("uuid3:", str(u3), u3.version, u3.urn)
print("uuid5:", str(u5), u5.version, uuid.UUID(bytes=u5.bytes) == u5, uuid.UUID(int=u5.int) == u5)
u4 = uuid.uuid4()
u7 = uuid.uuid7()
print("uuid4_7:", u4.version, len(u4.hex), u7.version, len(u7.bytes), u4 != u7)

# 6. secrets
tb = secrets.token_bytes(16)
th = secrets.token_hex(16)
tu = secrets.token_urlsafe(16)
rb = secrets.randbelow(100)
rbi = secrets.randbits(16)
ch = secrets.choice(["x", "y", "z"])
print("secrets:", len(tb), len(th), len(tu) >= 20, 0 <= rb < 100, 0 <= rbi < 65536, ch in ("x", "y", "z"))
print("secrets_cmp:", secrets.compare_digest(b"abc", b"abc"), secrets.compare_digest(b"abc", b"abd"))

# 7. hmac
h256 = hmac.new(b"secret-key", b"hello ", "sha256")
h256.update(b"world")
print("hmac_256:", h256.hexdigest(), h256.digest_size, h256.block_size)
h512 = hmac.new(b"k", b"msg", hashlib.sha512)
print("hmac_512:", h512.hexdigest(), h512.digest_size, h512.block_size)
hmd5 = hmac.digest(b"key", b"data", "md5")
print("hmac_md5:", hmd5.hex(), hmac.compare_digest(h256.digest(), hmac.digest(b"secret-key", b"hello world", "sha256")))
"#;
    assert_dual_backend_parity("web_data", src, &dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase35_importlib_pep451_pep420_zipimport_metadata_parity() {
    let dir = fresh_dir("importlib_full");
    let src = r#"
import os
import sys
import types
import zipfile
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import importlib.resources
import importlib.metadata

work = os.getcwd()

# 1. types
ns = types.SimpleNamespace(a=1, b="two")
ns.c = 3
print("types_ns:", ns.a, ns.b, ns.c)
mp = types.MappingProxyType({"k": 42})
mp_ro = False
try:
    mp["k"] = 99
except TypeError:
    mp_ro = True
print("types_mp:", mp["k"], len(mp), mp_ro)

# 2. PEP 451 custom sys.meta_path finder + loader + reload
gen = [0]
class VirtLoader(importlib.abc.Loader):
    def exec_module(self, module):
        gen[0] += 1
        code = f"GENERATION = {gen[0]}\ndef compute(x): return x * 10 + GENERATION\n"
        exec(code, module.__dict__)

class VirtFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "virtual_pep451_mod":
            return importlib.machinery.ModuleSpec(fullname, VirtLoader(), origin="<virtual>")
        return None

finder = VirtFinder()
sys.meta_path.insert(0, finder)
try:
    import virtual_pep451_mod
    m_before = virtual_pep451_mod
    print("pep451_1:", virtual_pep451_mod.GENERATION, virtual_pep451_mod.compute(4), virtual_pep451_mod.__spec__.origin)
    reloaded = importlib.reload(virtual_pep451_mod)
    print("pep451_reload:", reloaded is m_before, virtual_pep451_mod.GENERATION, virtual_pep451_mod.compute(4))
finally:
    sys.meta_path.remove(finder)

# 3. importlib.util.spec_from_file_location + reload on file edit
dyn_file = os.path.join(work, "dyn_loaded.py")
with open(dyn_file, "w") as f:
    f.write("VAL = 100\ndef tag(): return 'v1'\n")
spec = importlib.util.spec_from_file_location("dyn_loaded", dyn_file)
dmod = importlib.util.module_from_spec(spec)
sys.modules["dyn_loaded"] = dmod
spec.loader.exec_module(dmod)
print("file_loc_1:", dmod.VAL, dmod.tag())
with open(dyn_file, "w") as f:
    f.write("VAL = 2000\ndef tag(): return 'v2_updated'\n")
importlib.invalidate_caches()
importlib.reload(dmod)
print("file_loc_2:", dmod.VAL, dmod.tag())

# 4. PEP 420 implicit multi-directory namespace package
dir_a = os.path.join(work, "ns_dir_a")
dir_b = os.path.join(work, "ns_dir_b")
os.makedirs(os.path.join(dir_a, "split_ns"), exist_ok=True)
os.makedirs(os.path.join(dir_b, "split_ns"), exist_ok=True)
with open(os.path.join(dir_a, "split_ns", "alpha.py"), "w") as f:
    f.write("A = 'from_a'\n")
with open(os.path.join(dir_b, "split_ns", "beta.py"), "w") as f:
    f.write("B = 'from_b'\n")
sys.path.insert(0, dir_b)
sys.path.insert(0, dir_a)
import split_ns.alpha
import split_ns.beta
print("pep420:", split_ns.alpha.A, split_ns.beta.B, len(list(split_ns.__path__)))

# 5. zipimport + importlib.resources over zip archive
zip_path = os.path.join(work, "bundle_mods.zip")
with zipfile.ZipFile(zip_path, "w") as zf:
    zf.writestr("zipmod_top.py", "ZVAL = 777\n")
    zf.writestr("zpkg/__init__.py", "PKG = 'zpkg-root'\n")
    zf.writestr("zpkg/sub.py", "SUB = 'zpkg-sub'\n")
    zf.writestr("zpkg/greeting.txt", "hello from zip resource")
sys.path.insert(0, zip_path)
import zipmod_top
import zpkg
import zpkg.sub
res_txt = importlib.resources.files("zpkg").joinpath("greeting.txt").read_text(encoding="utf-8")
print("zipimport:", zipmod_top.ZVAL, zpkg.PKG, zpkg.sub.SUB, res_txt)

# 6. importlib.metadata (.dist-info + PEP 503 normalization + entry_points + EntryPoint.load)
site_dir = os.path.join(work, "fake_site")
dist_dir = os.path.join(site_dir, "demo_pkg-2.5.1.dist-info")
os.makedirs(dist_dir, exist_ok=True)
with open(os.path.join(site_dir, "demo_plugin_mod.py"), "w") as f:
    f.write("def run_plugin(): return 'plugin-loaded-ok'\n")
with open(os.path.join(dist_dir, "METADATA"), "w") as f:
    f.write(
        "Metadata-Version: 2.1\n"
        "Name: Demo_Pkg\n"
        "Version: 2.5.1\n"
        "Summary: Sample package metadata\n"
        "Requires-Dist: requests>=2.0\n"
        "Requires-Dist: click>=8.0\n"
    )
with open(os.path.join(dist_dir, "entry_points.txt"), "w") as f:
    f.write("[demo.plugins]\nrunner = demo_plugin_mod:run_plugin\n")
with open(os.path.join(dist_dir, "top_level.txt"), "w") as f:
    f.write("demo_plugin_mod\n")
sys.path.insert(0, site_dir)

print("meta_ver:", importlib.metadata.version("demo-pkg"), importlib.metadata.version("Demo_Pkg"))
md = importlib.metadata.metadata("demo-pkg")
print("meta_sum:", md["Summary"], importlib.metadata.requires("demo-pkg"))
eps = list(importlib.metadata.entry_points(group="demo.plugins"))
print("meta_ep:", len(eps), eps[0].name, eps[0].value, eps[0].load()())
missing_ok = False
try:
    importlib.metadata.version("nonexistent-pkg-xyz-999")
except importlib.metadata.PackageNotFoundError:
    missing_ok = True
print("meta_missing:", missing_ok)
"#;
    assert_dual_backend_parity("importlib_full", src, &dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase35_importlib_resources_pyc_bundle_integration() {
    let dir = fresh_dir("bundle_resources");
    let main_py = dir.join("main.py");
    let script = r#"
import importlib.resources

root = importlib.resources.files("myapp")
txt = root.joinpath("config/welcome.txt").read_text()
raw = (root / "config" / "welcome.txt").read_bytes()
print("bundle_res:", txt, len(raw))
with importlib.resources.as_file(root.joinpath("config/welcome.txt")) as p:
    with open(str(p), "r") as f:
        print("as_file:", f.read())
"#;
    fs::write(&main_py, script).unwrap_or_else(|e| panic!("write main.py failed: {e}"));

    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        let suffix = match backend {
            CodegenBackend::Cranelift => "clif",
            CodegenBackend::Llvm => "llvm",
        };
        let exe = dir.join(format!("bundle_app_{suffix}"));
        let opts = LinkOptions {
            aot: AotOptions {
                backend,
                optimize: true,
                optimize_level: 3,
                ..AotOptions::default()
            },
            assets: vec![BundledAsset {
                name: "myapp/config/welcome.txt".to_owned(),
                bytes: b"bundled-via-pyc".to_vec(),
            }],
            ..LinkOptions::default()
        };
        let rep = build_project_executable(&main_py, &exe, &opts)
            .unwrap_or_else(|e| panic!("linker build ({suffix}) failed: {e}"));
        let out = Command::new(&rep.exe_path)
            .current_dir(&dir)
            .output()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", rep.exe_path.display()));
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            out.status.success(),
            "bundle_app ({suffix}) failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert_eq!(
            stdout,
            "bundle_res: bundled-via-pyc 15\nas_file: bundled-via-pyc\n"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}
