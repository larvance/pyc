//! Phase 23 Grand Verification Suite — High-Performance `PyStr`, Cached Hashes,
//! `sys.intern`, Full `codecs` Registry, Complete `str`/`bytes` Methods & Formatting:
//! 1. ASCII fast-path, BMP/astral checkpointed UTF-8 indexing & slicing, `sys.intern` identity,
//!    and cached-hash `dict` lookup consistency.
//! 2. `codecs` roundtrips across 15+ encodings (`utf-8`, `utf-8-sig`, `ascii`, `latin-1`,
//!    `utf-16`/`le`/`be`, `utf-32`/`le`/`be`, `cp1252`, `iso-8859-2`, `koi8-r`, `shift_jis`,
//!    `gbk`, `raw_unicode_escape`, `unicode_escape`, `rot_13`, `hex`), PEP 383 `surrogateescape`,
//!    `surrogatepass`, error handlers, `IncrementalDecoder` chunk splitting, `codecs.register_error`,
//!    and `codecs.open`.
//! 3. Complete `str` and `bytes` method parity (`maketrans`/`translate`, `fromhex`/`hex`,
//!    `partition`, `removeprefix`, `center`/`zfill`, predicates) + `%` printf & PEP 3101 formatting.
//! 4. 1M string-indexing (10KB ASCII + 10KB checkpointed UTF-8) + cached-hash dict benchmark vs CPython 3.14.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{AotOptions, CodegenBackend, build_executable_from_bytes};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase23_{tag}_{}_{n}", std::process::id()));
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
fn phase23_pystr_ascii_unicode_astral_indexing_slicing_and_intern_parity() {
    let src = r#"
import sys

# ASCII fast path
a = "abcdefghijklmnopqrstuvwxyz0123456789" * 10
print("ascii_len:", len(a), a[0], a[35], a[-1], a[5:15], a[20:5:-3])

# Mixed BMP + astral (Greek + Cyrillic + CJK + Math Bold Capital A U+1D400)
# Length > 128 chars triggers 64-char checkpoint table in PyStr
unit = "A\u03b1\u0416\u4e2d\U0001d400z"
u = unit * 60
print("utf8_len:", len(u))
print("utf8_idx:", u[0], u[1], u[2], u[3], u[4], u[63], u[64], u[127], u[128], u[255], u[-1], u[-2])
print("utf8_ord:", ord(u[4]), ord(chr(0x1d400)), chr(0x4e2d) == "\u4e2d")
print("utf8_slice1:", u[60:72])
print("utf8_slice2:", u[10:40:4])
print("utf8_rev:", u[20:5:-3])
print("utf8_find:", u.find("\U0001d400"), u.find("\U0001d400", 5), u.rfind("\u4e2d", 0, 100), u.count("\u03b1", 0, 60))

# sys.intern canonical identity + cached-hash dict consistency
s1 = sys.intern("alpha_" + "beta")
s2 = sys.intern("alp" + "ha_beta")
print("intern_is:", s1 is s2, s1 == s2, hash(s1) == hash("alpha_beta"))
d = {s1: 42, "gamma": 99}
k_dyn = "alp" + "ha_beta"
print("dict_intern_hit:", d[k_dyn], d[s2], k_dyn in d)

# Single-char ASCII caching identity
c1 = a[0]
c2 = a[36]
print("ascii_char_eq:", c1 == c2, ord(c1), ord(b"A"))
"#;

    let dir = fresh_dir("pystr_intern");
    let (py_out, _) = run_cpython_timed(src, &dir);
    let (aot_out, _) = run_aot_timed("pystr_intern", src, &dir, AotOptions::default());
    assert_eq!(
        aot_out, py_out,
        "PyStr indexing/slicing/intern parity mismatch"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase23_codecs_12_encodings_surrogateescape_and_custom_handlers_parity() {
    let src = r#"
import codecs

# 1. Roundtrips across 14+ encodings
samples = [
    ("utf-8", "Hello \u00e9\u03b1\u4e2d\U0001d400"),
    ("utf-8-sig", "BOM test \u00fc"),
    ("ascii", "Pure ASCII 123!"),
    ("latin-1", "Caf\u00e9 \u0080\u009f\u00ff"),
    ("utf-16", "UTF16 \u03b1\U0001d400"),
    ("utf-16-le", "UTF16LE \u4e2d\U0001d400"),
    ("utf-16-be", "UTF16BE \u4e2d\U0001d400"),
    ("utf-32", "UTF32 \u03b1\U0001d400"),
    ("utf-32-le", "UTF32LE \u4e2d"),
    ("utf-32-be", "UTF32BE \u4e2d"),
    ("cp1252", "Euro \u20ac Caf\u00e9"),
    ("iso-8859-2", "Polski \u0142\u017c"),
    ("koi8-r", "\u041f\u0440\u0438\u0432\u0435\u0442"),
    ("shift_jis", "\u65e5\u672c\u8a9e"),
    ("gbk", "\u4e2d\u6587"),
    ("raw_unicode_escape", "raw \u4e2d \U0001d400"),
    ("unicode_escape", "line1\n\u4e2d\t\\end"),
]
for enc, text in samples:
    b = text.encode(enc)
    rt = b.decode(enc)
    b2 = codecs.encode(text, enc)
    rt2 = codecs.decode(b2, enc)
    b3 = bytes(text, enc)
    rt3 = str(b3, enc)
    assert rt == text and rt2 == text and rt3 == text and b == b2 == b3, (enc, rt, text)
print("roundtrips_ok:", len(samples))

# 2. Transforms: rot_13 & hex
print("rot13:", codecs.encode("Hello World 123", "rot_13"))
print("hex_enc:", codecs.encode(b"\xde\xad\xbe\xef", "hex"))
print("hex_dec:", codecs.decode(b"deadbeef", "hex"))

# 3. PEP 383 surrogateescape lossless roundtrip
raw_bad = b"head\x80\xff\xfe\x81tail"
escaped = raw_bad.decode("utf-8", "surrogateescape")
print("surr_len:", len(escaped), ord(escaped[4]), ord(escaped[5]), repr(escaped))
print("surr_slice:", repr(escaped[3:9]))
print("surr_roundtrip:", escaped.encode("utf-8", "surrogateescape") == raw_bad)

# 4. surrogatepass & error handlers
lone = chr(0xd800) + "ok"
sp_bytes = lone.encode("utf-8", "surrogatepass")
print("surrpass_rt:", sp_bytes.decode("utf-8", "surrogatepass") == lone, len(sp_bytes))
print("ignore:", "a\u00e9b".encode("ascii", "ignore"))
print("replace:", "a\u00e9b".encode("ascii", "replace"))
print("backslash:", "a\u00e9\u4e2db".encode("ascii", "backslashreplace"))
print("xmlcharref:", "a\u00e9b".encode("ascii", "xmlcharrefreplace"))
print("dec_replace:", b"ab\xffcd".decode("utf-8", "replace"))
print("dec_ignore:", b"ab\xffcd".decode("utf-8", "ignore"))

# 5. Strict UnicodeEncodeError / UnicodeDecodeError / LookupError
for label, fn in [
    ("enc_err", lambda: "\u00e9".encode("ascii", "strict")),
    ("dec_err", lambda: b"\xff".decode("utf-8", "strict")),
    ("lookup_err", lambda: codecs.lookup("nonexistent_xyz_codec")),
]:
    try:
        fn()
        print(label, "MISSED")
    except (UnicodeEncodeError, UnicodeDecodeError, LookupError) as e:
        print(label, type(e).__name__)

# 6. IncrementalDecoder across split UTF-8 multi-byte character
inc = codecs.getincrementaldecoder("utf-8")()
mb = "\u4e2d\U0001d400".encode("utf-8")
parts = []
for i in range(len(mb)):
    parts.append(inc.decode(mb[i:i+1], final=(i == len(mb) - 1)))
print("inc_decoded:", "".join(parts) == "\u4e2d\U0001d400")

# 7. Custom error handler via codecs.register_error
def custom_star(exc):
    return ("*", exc.end)

codecs.register_error("my_star", custom_star)
print("custom_err_enc:", "a\u00e9b\u4e2dc".encode("ascii", "my_star"))
print("custom_err_dec:", b"x\xffy".decode("ascii", "my_star"))

# 8. codecs.open roundtrip
with codecs.open("codec_test.txt", "w", encoding="utf-16") as f:
    f.write("Hello \u03b1\u4e2d")
with codecs.open("codec_test.txt", "r", encoding="utf-16") as f:
    print("codecs_open:", f.read())
"#;

    let dir = fresh_dir("codecs_full");
    let (py_out, _) = run_cpython_timed(src, &dir);
    let (aot_out, _) = run_aot_timed("codecs_full", src, &dir, AotOptions::default());
    assert_eq!(aot_out, py_out, "codecs & error-handler parity mismatch");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase23_str_bytes_methods_and_printf_pep3101_formatting_parity() {
    let src = r#"
# str methods
print("rmpfx:", "pre_hello".removeprefix("pre_"), "hello".removeprefix("pre_"))
print("rmsfx:", "hello_suf".removesuffix("_suf"), "hello".removesuffix("_suf"))
print("part:", "a=b=c".partition("="), "a=b=c".rpartition("="), "abc".partition("="), "abc".rpartition("="))
print("just:", "hi".center(7, "-"), "hi".center(6, "-"), "hi".ljust(5, "."), "hi".rjust(5, "."))
print("zfill:", "42".zfill(5), "-42".zfill(5), "+7".zfill(4))
print("tabs:", "a\tb\tc".expandtabs(4))
print("case:", "Hello World".swapcase(), "Stra\u00dfe".casefold())
print("preds:", "abc".isascii(), "\u00e9".isascii(), "123".isdecimal(), "foo_1".isidentifier(), "1foo".isidentifier())
print("preds2:", "abc".islower(), "ABC".isupper(), "Hello World".istitle(), "hi\n".isprintable(), "hi ".isprintable())
print("lines:", "a\nb\r\nc".splitlines(), "a\nb\r\nc".splitlines(True))
print("sw_tup:", "hello.py".startswith(("he", "wo")), "hello.py".endswith((".rs", ".py")), "abcdef".startswith("cd", 2, 5))

tbl = str.maketrans("aeiou", "12345", "xyz")
print("trans:", "hello world xyz".translate(tbl))

# bytes methods
b = b"  Hello, World!  "
print("bhex:", b"\x01\xab\xff".hex(), b"\x01\xab\xff".hex(":"), bytes.fromhex("01 ab ff"))
print("bcase:", b.upper(), b.lower(), b.strip(), b.lstrip(), b.rstrip())
print("bsplit:", b"a,b,c".split(b","), b"a,b,c".rsplit(b",", 1), b"-".join([b"x", b"y", b"z"]))
print("brepl:", b"foo bar foo".replace(b"foo", b"baz", 1))
print("bfind:", b"abcabc".find(b"bc"), b"abcabc".rfind(b"bc"), b"abcabc".count(b"bc"))
print("bpart:", b"k=v=z".partition(b"="), b"k=v=z".rpartition(b"="))
print("brm:", b"pre_x".removeprefix(b"pre_"), b"x_suf".removesuffix(b"_suf"))

# printf % formatting
print("pct1:", "name=%s age=%04d pi=%.2f hex=%#x pct=%%" % ("Ada", 42, 3.14159, 255))
print("pct2:", "%-6s|%6s|%r" % ("a", "b", "hi"))
print("pct_map:", "%(k)s=%(v)+d" % {"k": "score", "v": 7})

# PEP 3101 str.format & str.format_map
class Pt:
    def __init__(self, x, y):
        self.x = x
        self.y = y

p = Pt(10, 20)
print("fmt1:", "{0!r} {1:>6} {p.x},{p.y} {arr[1]}".format("hi", 7, p=p, arr=[100, 200]))
print("fmt_nested:", "{val:>{w}}".format(val="ok", w=6))
print("fmt_map:", "{a}-{b:03d}".format_map({"a": "id", "b": 9}))
"#;

    let dir = fresh_dir("str_bytes_fmt");
    let (py_out, _) = run_cpython_timed(src, &dir);
    let (aot_out, _) = run_aot_timed("str_bytes_fmt", src, &dir, AotOptions::default());
    assert_eq!(
        aot_out, py_out,
        "str/bytes methods & formatting parity mismatch"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase23_1m_str_index_and_cached_hash_dict_benchmark() {
    let src = r#"
import sys

def bench_str_and_dict():
    # 10KB ASCII + 10KB checkpointed UTF-8 strings
    ascii_s = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_-" * 160
    utf8_s = ("A\u03b1\u0416\u4e2d\U0001d400z" * 1700)
    n_a = len(ascii_s)
    n_u = len(utf8_s)

    # 300K ASCII O(1) indexing + 200K checkpointed UTF-8 indexing
    hits = 0
    for i in range(300000):
        ch = ascii_s[(i * 7) % n_a]
        if ch == "a":
            hits = hits + 1
    for i in range(200000):
        ch = utf8_s[(i * 13) % n_u]
        if ch == "\u4e2d":
            hits = hits + 1

    # 500K cached-hash dict lookups with long string keys
    keys = [sys.intern("long_identifier_key_number_" + str(k) + "_suffix_payload") for k in range(64)]
    table = {}
    for idx in range(len(keys)):
        table[keys[idx]] = idx * 3 + 1
    acc = 0
    for i in range(500000):
        acc = acc + table[keys[i & 63]]
    return hits, acc

print(bench_str_and_dict())
"#;

    let dir = fresh_dir("bench_str");
    let (py_out, py_secs) = run_cpython_timed(src, &dir);
    let (aot_out, aot_secs) = run_aot_timed(
        "bench_str",
        src,
        &dir,
        AotOptions {
            backend: CodegenBackend::Llvm,
            optimize_level: 3,
            ..AotOptions::default()
        },
    );
    assert_eq!(
        aot_out, py_out,
        "1M str-index + dict-lookup benchmark parity mismatch"
    );
    println!(
        "[Phase 23] 500K str-index (10KB ASCII+UTF8) + 500K cached-hash dict lookup: CPython={py_secs:.4}s, pyc(LLVM -O3)={aot_secs:.4}s (ratio={:.2}x)",
        py_secs / aot_secs.max(1e-9)
    );
    // Before Phase 23, 200K indexes on a 10KB UTF-8 string did 2 BILLION UTF-8 char decodes!
    assert!(
        aot_secs < 4.0,
        "expected O(1) PyStr indexing + cached hash performance (<4.0s), got {aot_secs:.4}s"
    );
    let _ = fs::remove_dir_all(&dir);
}
