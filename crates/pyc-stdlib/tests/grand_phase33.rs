//! Phase 33 Grand Verification Suite — Production Core Data, Compression, Time,
//! Serialization, Logging, Decimal & SQLite Standard Library Modules.
//!
//! Verifies CPython 3.14 parity on BOTH Cranelift and LLVM `-O3` plus true cross-process
//! binary interoperability (CPython <-> `pyc`) for:
//! - `datetime`, `zoneinfo` (IANA TZif + PEP 495 `fold`), `calendar`
//! - `gzip`, `bz2`, `lzma`, `compression.zstd` (PEP 784), `zipfile`, `tarfile`
//! - `pickle` (Protocols 0..=5 cross-process roundtrips + `__getstate__`/`__setstate__`/`__reduce__`)
//! - `decimal`, `logging`, `sqlite3` (DB-API 2.0, transactions, `Row`, UDFs, aggregates, `backup`)

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, CodegenBackend, build_executable_from_bytes};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase33_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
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
fn phase33_datetime_zoneinfo_calendar_parity() {
    let dir = fresh_dir("dt_zi_cal");
    let src = r#"
import datetime
from datetime import date, time, datetime as dt, timedelta, timezone, UTC
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import calendar

# 1. Core date / time / timedelta arithmetic
d1 = date(2024, 2, 28)
d2 = d1 + timedelta(days=2)
print("leap_date:", d1.isoformat(), d2.isoformat(), (d2 - d1).days, d2.weekday(), d2.isoweekday())
print("fromiso_date:", date.fromisoformat("2024-02-29").toordinal(), date.fromordinal(738945).isoformat())

td = timedelta(days=2, hours=5, minutes=30, seconds=15, microseconds=500000)
print("td:", td.days, td.seconds, td.microseconds, td.total_seconds(), (td * 2).days, td // timedelta(hours=1))

t1 = time(14, 35, 9, 123456)
print("time:", t1.isoformat(), t1.strftime("%H:%M:%S.%f"))

# 2. Naive & aware datetime + strftime/strptime + fromisoformat
dt_naive = dt(2024, 7, 4, 18, 30, 45)
print("naive_fmt:", dt_naive.strftime("%Y/%m/%d %H:%M:%S %A %B"))
dt_parsed = dt.strptime("2024/07/04 18:30:45", "%Y/%m/%d %H:%M:%S")
print("parsed_eq:", dt_parsed == dt_naive, dt_parsed.isoformat())
dt_iso = dt.fromisoformat("2024-07-04T18:30:45+02:00")
print("iso_utc:", dt_iso.astimezone(UTC).isoformat())

# 3. ZoneInfo IANA TZif + PEP 495 DST fold=0 vs fold=1
ny = ZoneInfo("America/New_York")
lon = ZoneInfo("Europe/London")
tok = ZoneInfo("Asia/Tokyo")

# Winter (EST, -05:00) vs Summer (EDT, -04:00)
dt_win = dt(2024, 1, 15, 12, 0, tzinfo=ny)
dt_sum = dt(2024, 7, 15, 12, 0, tzinfo=ny)
print("ny_win:", dt_win.isoformat(), dt_win.tzname(), int(dt_win.utcoffset().total_seconds()), int(dt_win.dst().total_seconds()))
print("ny_sum:", dt_sum.isoformat(), dt_sum.tzname(), int(dt_sum.utcoffset().total_seconds()), int(dt_sum.dst().total_seconds()))

# Fall-back ambiguous hour: 2024-11-03 01:30 America/New_York (EDT fold=0 vs EST fold=1)
amb0 = dt(2024, 11, 3, 1, 30, tzinfo=ny, fold=0)
amb1 = dt(2024, 11, 3, 1, 30, tzinfo=ny, fold=1)
print("fold0:", amb0.isoformat(), amb0.tzname(), int(amb0.timestamp()))
print("fold1:", amb1.isoformat(), amb1.tzname(), int(amb1.timestamp()))
print("fold_diff:", int(amb1.timestamp() - amb0.timestamp()))

# Cross-timezone conversion
print("ny_to_tok:", dt_sum.astimezone(tok).isoformat(), dt_sum.astimezone(lon).isoformat())

# Missing timezone raises ZoneInfoNotFoundError
try:
    ZoneInfo("Mars/Olympus_Mons")
    print("bad_zi: unexpected")
except ZoneInfoNotFoundError:
    print("bad_zi: caught")

# 4. Calendar functions
print("cal_leap:", calendar.isleap(2000), calendar.isleap(1900), calendar.isleap(2024), calendar.leapdays(2000, 2025))
mr = calendar.monthrange(2024, 2)
print("cal_range:", (int(mr[0]), mr[1]), mr[0] == calendar.THURSDAY, int(calendar.weekday(2024, 7, 4)))
print("cal_matrix_rows:", len(calendar.monthcalendar(2024, 2)), calendar.monthcalendar(2024, 2)[0])
print("cal_timegm:", calendar.timegm((2024, 1, 1, 0, 0, 0)))
print("cal_names:", calendar.day_name[0], calendar.day_abbr[6], calendar.month_name[2], calendar.month_abbr[12])
"#;
    assert_dual_backend_parity("dt_zi_cal", src, &dir);
}

#[test]
fn phase33_compression_zip_tar_cross_interop() {
    let dir = fresh_dir("archives");

    // Step 1: Dual-backend parity for in-memory & file compression + zip + tar
    let parity_src = r#"
import gzip
import bz2
import lzma
from compression import zstd
import zipfile
import tarfile
import io

payload = (b"The quick brown fox jumps over the lazy dog. 0123456789\n" * 40)

# Direct codec roundtrips
for name, mod in [("gzip", gzip), ("bz2", bz2), ("lzma", lzma), ("zstd", zstd)]:
    c = mod.compress(payload)
    d = mod.decompress(c)
    print(name, d == payload, len(c) < len(payload))

# In-memory ZIP with stored & deflated entries
zbuf = io.BytesIO()
with zipfile.ZipFile(zbuf, "w") as zf:
    zf.writestr("hello.txt", "Hello ZIP world!")
    zf.writestr("nested/data.bin", payload, compress_type=zipfile.ZIP_DEFLATED)
    zf.writestr("raw.txt", b"stored payload", compress_type=zipfile.ZIP_STORED)

zbytes = zbuf.getvalue()
with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
    names = zf.namelist()
    print("zip_names:", names)
    print("zip_hello:", zf.read("hello.txt").decode("utf-8"))
    print("zip_data_ok:", zf.read("nested/data.bin") == payload)
    print("zip_raw_ok:", zf.read("raw.txt") == b"stored payload")

# In-memory TAR across plain, gz, bz2, xz
for mode_w, mode_r in [("w", "r"), ("w:gz", "r:gz"), ("w:bz2", "r:bz2"), ("w:xz", "r:xz")]:
    tbuf = io.BytesIO()
    with tarfile.open(fileobj=tbuf, mode=mode_w) as tf:
        info = tarfile.TarInfo("dir/sample.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    raw_tar = tbuf.getvalue()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode=mode_r) as tf:
        members = tf.getnames()
        f = tf.extractfile("dir/sample.txt")
        got = f.read()
        print("tar", mode_w, members, got == payload)
"#;
    assert_dual_backend_parity("archives_parity", parity_src, &dir);

    // Step 2: True cross-process binary interoperability (CPython writes -> pyc reads; pyc writes -> CPython reads)
    let cpy_write = r#"
import gzip, bz2, lzma, zipfile, tarfile, io
from compression import zstd

data = b"Cross-interop payload! " * 100
with open("cpy.gz", "wb") as f:
    f.write(gzip.compress(data))
with open("cpy.bz2", "wb") as f:
    f.write(bz2.compress(data))
with open("cpy.xz", "wb") as f:
    f.write(lzma.compress(data))
with open("cpy.zst", "wb") as f:
    f.write(zstd.compress(data))
with zipfile.ZipFile("cpy.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("a.txt", "alpha")
    zf.writestr("sub/b.bin", data)
with tarfile.open("cpy.tar.gz", "w:gz") as tf:
    ti = tarfile.TarInfo("doc/readme.txt")
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))
print("cpy_wrote_ok")
"#;
    assert_eq!(run_cpython(cpy_write, &dir).trim(), "cpy_wrote_ok");

    let pyc_read_and_write = r#"
import gzip, bz2, lzma, zipfile, tarfile, io
from compression import zstd

expected = b"Cross-interop payload! " * 100
assert gzip.decompress(open("cpy.gz", "rb").read()) == expected
assert bz2.decompress(open("cpy.bz2", "rb").read()) == expected
assert lzma.decompress(open("cpy.xz", "rb").read()) == expected
assert zstd.decompress(open("cpy.zst", "rb").read()) == expected
with zipfile.ZipFile("cpy.zip", "r") as zf:
    assert zf.namelist() == ["a.txt", "sub/b.bin"]
    assert zf.read("a.txt") == b"alpha"
    assert zf.read("sub/b.bin") == expected
with tarfile.open("cpy.tar.gz", "r:gz") as tf:
    assert tf.getnames() == ["doc/readme.txt"]
    assert tf.extractfile("doc/readme.txt").read() == expected

# Now write archives from pyc for CPython 3.14 to verify
with open("pyc.gz", "wb") as f:
    f.write(gzip.compress(expected))
with open("pyc.bz2", "wb") as f:
    f.write(bz2.compress(expected))
with open("pyc.xz", "wb") as f:
    f.write(lzma.compress(expected))
with open("pyc.zst", "wb") as f:
    f.write(zstd.compress(expected))
with zipfile.ZipFile("pyc.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("from_pyc.txt", "hello from pyc")
    zf.writestr("deep/blob.bin", expected)
with tarfile.open("pyc.tar.gz", "w:gz") as tf:
    ti = tarfile.TarInfo("pkg/data.bin")
    ti.size = len(expected)
    tf.addfile(ti, io.BytesIO(expected))
print("pyc_interop_ok")
"#;

    let cpy_verify_pyc = r#"
import gzip, bz2, lzma, zipfile, tarfile
from compression import zstd

expected = b"Cross-interop payload! " * 100
assert gzip.decompress(open("pyc.gz", "rb").read()) == expected
assert bz2.decompress(open("pyc.bz2", "rb").read()) == expected
assert lzma.decompress(open("pyc.xz", "rb").read()) == expected
assert zstd.decompress(open("pyc.zst", "rb").read()) == expected
with zipfile.ZipFile("pyc.zip", "r") as zf:
    assert zf.namelist() == ["from_pyc.txt", "deep/blob.bin"]
    assert zf.read("from_pyc.txt") == b"hello from pyc"
    assert zf.read("deep/blob.bin") == expected
with tarfile.open("pyc.tar.gz", "r:gz") as tf:
    assert tf.getnames() == ["pkg/data.bin"]
    assert tf.extractfile("pkg/data.bin").read() == expected
print("cpy_verified_pyc_ok")
"#;

    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        assert_eq!(
            run_aot("archive_interop", pyc_read_and_write, &dir, backend).trim(),
            "pyc_interop_ok"
        );
        assert_eq!(
            run_cpython(cpy_verify_pyc, &dir).trim(),
            "cpy_verified_pyc_ok"
        );
    }
}

#[test]
fn phase33_pickle_protocols_0_to_5_cross_interop() {
    let dir = fresh_dir("pickle");

    // Shared class definitions + payload builder used identically by CPython and pyc
    let common_defs = r#"
import pickle

class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

class CustomState:
    def __init__(self, secret, tag):
        self.secret = secret
        self.tag = tag
    def __getstate__(self):
        return {"tag": self.tag, "secret_doubled": self.secret * 2}
    def __setstate__(self, st):
        self.tag = st["tag"]
        self.secret = st["secret_doubled"] // 2

def make_reduced(a, b):
    return Reduced(a, b)

class Reduced:
    def __init__(self, a, b):
        self.a = a
        self.b = b
    def __reduce__(self):
        return (make_reduced, (self.a, self.b))

def build_payload():
    shared = [10, 20, "shared"]
    return {
        "none": None,
        "bools": (True, False),
        "ints": [0, 1, -1, 255, 65536, -100000, 123456789012345678901234567890],
        "floats": [0.0, -3.5, 1e12],
        "str": "hello unicode: cafe",
        "bytes": b"\x00\x01\x7f\x80\xffhello",
        "set_sorted": sorted(list({3, 1, 2})),
        "actual_set": {10, 20, 30},
        "shared_pair": [shared, shared],
        "point": Point(7, 11),
        "custom": CustomState(21, "alpha"),
        "reduced": Reduced("k", 99),
    }

def summarize(obj):
    p = obj["point"]
    c = obj["custom"]
    r = obj["reduced"]
    sp = obj["shared_pair"]
    return (
        obj["none"],
        obj["bools"],
        obj["ints"],
        obj["floats"],
        obj["str"],
        obj["bytes"],
        sorted(list(obj["actual_set"])),
        sp[0] is sp[1],
        sp[0],
        (p.x, p.y),
        (c.secret, c.tag),
        (r.a, r.b),
    )
"#;

    // 1. CPython writes protocols 0..=5
    let cpy_dump = format!(
        "{common_defs}\npayload = build_payload()\nfor proto in range(6):\n    with open(f'cpy_p{{proto}}.pkl', 'wb') as f:\n        pickle.dump(payload, f, protocol=proto)\nprint(summarize(payload))\n"
    );
    let expected_summary = run_cpython(&cpy_dump, &dir);

    // 2. pyc loads all 6 CPython pickles AND writes its own 6 pickles + tests PickleBuffer
    let pyc_roundtrip = format!(
        r#"{common_defs}
for proto in range(6):
    with open(f"cpy_p{{proto}}.pkl", "rb") as f:
        loaded = pickle.load(f)
    print(f"from_cpy_p{{proto}}:", summarize(loaded))

payload = build_payload()
for proto in range(6):
    with open(f"pyc_p{{proto}}.pkl", "wb") as f:
        pickle.dump(payload, f, protocol=proto)

# Protocol 5 PickleBuffer roundtrip
pb = pickle.PickleBuffer(b"zero-copy-bytes")
raw_pb = pickle.dumps(pb, protocol=5)
got_pb = pickle.loads(raw_pb)
print("pb_ok:", bytes(got_pb) == b"zero-copy-bytes")
"#
    );

    // 3. CPython loads all 6 pyc pickles and prints summaries
    let cpy_load = format!(
        r#"{common_defs}
for proto in range(6):
    with open(f"pyc_p{{proto}}.pkl", "rb") as f:
        loaded = pickle.load(f)
    print(f"from_pyc_p{{proto}}:", summarize(loaded))
"#
    );

    for backend in [CodegenBackend::Cranelift, CodegenBackend::Llvm] {
        let pyc_out = run_aot("pickle_interop", &pyc_roundtrip, &dir, backend);
        let mut expected_pyc_out = String::new();
        for proto in 0..6 {
            expected_pyc_out.push_str(&format!("from_cpy_p{proto}: {expected_summary}"));
        }
        expected_pyc_out.push_str("pb_ok: True\n");
        assert_eq!(
            pyc_out, expected_pyc_out,
            "pyc failed loading CPython pickles"
        );

        let cpy_out = run_cpython(&cpy_load, &dir);
        let mut expected_cpy_out = String::new();
        for proto in 0..6 {
            expected_cpy_out.push_str(&format!("from_pyc_p{proto}: {expected_summary}"));
        }
        assert_eq!(
            cpy_out, expected_cpy_out,
            "CPython failed loading pyc pickles"
        );
    }
}

#[test]
fn phase33_decimal_logging_sqlite3_parity() {
    let dir = fresh_dir("dec_log_sql");
    let src = r#"
import decimal
from decimal import Decimal, localcontext
import logging
import io
import sqlite3

# 1. Decimal precision, arithmetic, quantize, sqrt, all rounding modes
print("dec_add:", str(Decimal("0.1") + Decimal("0.2")))
print("dec_mul:", str(Decimal("12.34") * Decimal("-5.6")))
print("dec_norm:", str(Decimal("1.2000").normalize()))

modes = [
    decimal.ROUND_HALF_EVEN,
    decimal.ROUND_HALF_UP,
    decimal.ROUND_HALF_DOWN,
    decimal.ROUND_DOWN,
    decimal.ROUND_UP,
    decimal.ROUND_CEILING,
    decimal.ROUND_FLOOR,
    decimal.ROUND_05UP,
]
for m in modes:
    with localcontext() as ctx:
        ctx.rounding = m
        a = Decimal("2.5").quantize(Decimal("1"))
        b = Decimal("3.5").quantize(Decimal("1"))
        c = Decimal("-2.5").quantize(Decimal("1"))
        print("round", m, str(a), str(b), str(c))

with localcontext() as ctx:
    ctx.prec = 12
    print("dec_div:", str(Decimal("1") / Decimal("7")))
    print("dec_sqrt:", str(Decimal("2").sqrt()))

try:
    _ = Decimal("1") / Decimal("0")
except decimal.DivisionByZero:
    print("dec_divzero: caught")

# 2. Logging hierarchy, propagation, Formatter, Filter, StreamHandler
buf = io.StringIO()
root_app = logging.getLogger("app")
root_app.setLevel(logging.DEBUG)
root_app.propagate = False
h = logging.StreamHandler(buf)
h.setLevel(logging.INFO)
h.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))

class DropSecretFilter(logging.Filter):
    def filter(self, record):
        return "SECRET" not in record.getMessage()

h.addFilter(DropSecretFilter())
root_app.addHandler(h)

child = logging.getLogger("app.db")
child.debug("ignored debug")
child.info("connected to %s:%d", "localhost", 5432)
child.warning("SECRET token leaked")
child.error("query failed")
print("log_out:", buf.getvalue().strip().splitlines())

# 3. SQLite3 DB-API 2.0: transactions, bindings, Row, UDF, aggregate, backup
conn = sqlite3.connect(":memory:")
conn.executescript("""
    CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, score REAL);
""")
with conn:
    conn.executemany(
        "INSERT INTO users (name, score) VALUES (?, ?)",
        [("alice", 95.5), ("bob", 82.0), ("carol", 91.25)],
    )

# Transaction rollback on exception inside `with conn:`
try:
    with conn:
        conn.execute("INSERT INTO users (name, score) VALUES (:n, :s)", {"n": "dave", "s": 70.0})
        conn.execute("INSERT INTO users (name, score) VALUES (?, ?)", ("alice", 10.0))
except sqlite3.IntegrityError:
    print("sql_integrity: caught")

# Verify rollback removed dave
rows = conn.execute("SELECT name, score FROM users ORDER BY id").fetchall()
print("sql_after_rollback:", rows)

# Row factory (positional, negative, case-insensitive name lookup, keys)
conn.row_factory = sqlite3.Row
row = conn.execute("SELECT id, name, score FROM users WHERE name = :n", {"n": "bob"}).fetchone()
print("sql_row:", row[0], row[-1], row["NAME"], row["score"], row.keys(), len(row))

# Custom scalar UDF + aggregate UDF
conn.create_function("bonus", 1, lambda s: round(s * 1.1, 2))

class SumSq:
    def __init__(self):
        self.acc = 0.0
    def step(self, val):
        self.acc += val * val
    def finalize(self):
        return round(self.acc, 2)

conn.create_aggregate("sum_sq", 1, SumSq)
conn.row_factory = None
print("sql_udf:", conn.execute("SELECT bonus(score) FROM users WHERE name='bob'").fetchone())
print("sql_agg:", conn.execute("SELECT sum_sq(score) FROM users").fetchone())

# Online backup to a second in-memory DB
dst = sqlite3.connect(":memory:")
conn.backup(dst)
print("sql_backup:", dst.execute("SELECT name, score FROM users ORDER BY id").fetchall())
dst.close()
conn.close()
"#;
    assert_dual_backend_parity("dec_log_sql", src, &dir);
}
