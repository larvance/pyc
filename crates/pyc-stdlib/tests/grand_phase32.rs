//! Phase 32 Grand Verification Suite — Complete Python 3.14 `re` / `_sre` Dual-Engine
//! (Fast Linear-Time PikeVM + Full CPython-Exact Backtracking VM).
//!
//! Differential-tests 160+ regex cases derived from CPython's `Lib/test/re_tests.py`
//! across `str` and `bytes` patterns on BOTH Cranelift and LLVM `-O3` against CPython 3.14,
//! plus verifies linear-time ReDoS immunity on the PikeVM fast path.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyc_codegen::{AotOptions, CodegenBackend, build_executable_from_bytes};

static SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pyc_phase32_{tag}_{}_{n}", std::process::id()));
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

fn run_aot_timed(tag: &str, src: &str, cwd: &Path, backend: CodegenBackend) -> (String, f64) {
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
        "compiled binary ({suffix}) {tag} failed (code {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (stdout, secs)
}

fn assert_dual_backend_parity(tag: &str, src: &str, cwd: &Path) {
    let py_out = run_cpython(src, cwd);
    let (clif_out, _) = run_aot_timed(tag, src, cwd, CodegenBackend::Cranelift);
    assert_eq!(
        clif_out, py_out,
        "[{tag}] Cranelift stdout mismatch vs CPython 3.14!\n--- pyc (clif) ---\n{clif_out}\n--- python3.14 ---\n{py_out}"
    );
    let (llvm_out, _) = run_aot_timed(tag, src, cwd, CodegenBackend::Llvm);
    assert_eq!(
        llvm_out, py_out,
        "[{tag}] LLVM -O3 stdout mismatch vs CPython 3.14!\n--- pyc (llvm) ---\n{llvm_out}\n--- python3.14 ---\n{py_out}"
    );
}

#[test]
fn phase32_cpython_re_tests_160_cases_parity() {
    let dir = fresh_dir("re_160");
    let src = r#"
import re

# 160+ CPython Lib/test/re_tests.py-derived differential cases:
# (pattern, text, flags, mode) where mode in ("search", "match", "fullmatch")
CASES = [
    # Basic literals, anchors, dots, alternation
    (r"abc", "abc", 0, "search"),
    (r"abc", "xbc", 0, "search"),
    (r"abc", "axc", 0, "search"),
    (r"abc", "abx", 0, "search"),
    (r"abc", "xabcy", 0, "search"),
    (r"abc", "ababc", 0, "search"),
    (r"ab*c", "abc", 0, "search"),
    (r"ab*bc", "abc", 0, "search"),
    (r"ab*bc", "abbc", 0, "search"),
    (r"ab*bc", "abbbbc", 0, "search"),
    (r"ab+bc", "abbc", 0, "search"),
    (r"ab+bc", "abc", 0, "search"),
    (r"ab+bc", "abq", 0, "search"),
    (r"ab+bc", "abbbbc", 0, "search"),
    (r"ab?bc", "abbc", 0, "search"),
    (r"ab?bc", "abc", 0, "search"),
    (r"ab?bc", "abbbbc", 0, "search"),
    (r"ab?c", "abc", 0, "search"),
    (r"^abc$", "abc", 0, "search"),
    (r"^abc$", "abcc", 0, "search"),
    (r"^abc", "abcc", 0, "search"),
    (r"^abc$", "aabc", 0, "search"),
    (r"abc$", "aabc", 0, "search"),
    (r"abc$", "aabc\n", 0, "search"),
    (r"abc\Z", "aabc\n", 0, "search"),
    (r"abc\Z", "aabc", 0, "search"),
    (r"^", "abc", 0, "search"),
    (r"$", "abc", 0, "search"),
    (r"a.c", "abc", 0, "search"),
    (r"a.c", "axc", 0, "search"),
    (r"a.c", "a\nc", 0, "search"),
    (r"a.c", "a\nc", re.DOTALL, "search"),
    (r"a.*c", "axyzc", 0, "search"),
    (r"a.*c", "axyzd", 0, "search"),
    (r"a.*?c", "axcyczc", 0, "search"),
    (r"a.*c", "axcyczc", 0, "search"),
    # Character classes & edge cases
    (r"a[bc]d", "abc", 0, "search"),
    (r"a[bc]d", "abd", 0, "search"),
    (r"a[b-d]e", "abd", 0, "search"),
    (r"a[b-d]e", "ace", 0, "search"),
    (r"a[b-d]", "aac", 0, "search"),
    (r"a[-b]", "a-", 0, "search"),
    (r"a[b-]", "a-", 0, "search"),
    (r"a[]b]", "a]b", 0, "search"),
    (r"a[^]b]c", "axc", 0, "search"),
    (r"a[^]b]c", "a]c", 0, "search"),
    (r"a[^bc]d", "aed", 0, "search"),
    (r"a[^bc]d", "abd", 0, "search"),
    (r"a[^-b]c", "adc", 0, "search"),
    (r"a[^-b]c", "a-c", 0, "search"),
    (r"[\b]", "a\x08b", 0, "search"),
    (r"[\x41-\x43]+", "zABCy", 0, "search"),
    (r"[\u03b1-\u03b3]+", "x\u03b1\u03b2\u03b3y", 0, "search"),
    # Alternation & leftmost-first priority
    (r"ab|cd", "abc", 0, "search"),
    (r"ab|cd", "abcd", 0, "search"),
    (r"a|ab", "ab", 0, "search"),
    (r"ab|a", "ab", 0, "search"),
    (r"(a|ab)(c|bc)", "abc", 0, "search"),
    (r"(ab|a)(bc|c)", "abc", 0, "search"),
    (r"()ef", "def", 0, "search"),
    (r"a\(b", "a(b", 0, "search"),
    (r"a\(*b", "ab", 0, "search"),
    (r"a\(*b", "a((b", 0, "search"),
    (r"a\\b", "a\\b", 0, "search"),
    (r"((a))", "abc", 0, "search"),
    (r"(a)b(c)", "abc", 0, "search"),
    (r"a+b+c", "aabbabc", 0, "search"),
    (r"(a+|b)*", "ab", 0, "search"),
    (r"(a+|b)+", "ab", 0, "search"),
    (r"(a+|b)?", "ab", 0, "search"),
    (r"[^ab]*", "cde", 0, "search"),
    (r"([abc])*d", "abbbcd", 0, "search"),
    (r"([abc])*bcd", "abcd", 0, "search"),
    (r"a|b|c|d|e", "e", 0, "search"),
    (r"(a|b|c|d|e)f", "ef", 0, "search"),
    (r"abcd*efg", "abcdefg", 0, "search"),
    (r"ab*", "xabyabbbz", 0, "search"),
    (r"ab*", "xayabbbz", 0, "search"),
    (r"(ab|cd)e", "abcde", 0, "search"),
    (r"[abhgefdc]ij", "hij", 0, "search"),
    (r"(a|b)c*d", "abcd", 0, "search"),
    (r"(ab|ab*)bc", "abc", 0, "search"),
    (r"a([bc]*)c*", "abc", 0, "search"),
    (r"a([bc]*)(c*d)", "abcd", 0, "search"),
    (r"a([bc]+)(c*d)", "abcd", 0, "search"),
    (r"a([bc]*)(c+d)", "abcd", 0, "search"),
    (r"a[bcd]*dcdcde", "adcdcde", 0, "search"),
    (r"(ab|a)b*c", "abc", 0, "search"),
    (r"((a)(b)c)(d)", "abcd", 0, "search"),
    # Brace quantifiers & malformed literal braces
    (r"a{3}", "aaaaa", 0, "search"),
    (r"a{2,4}", "aaaaa", 0, "search"),
    (r"a{2,4}?", "aaaaa", 0, "search"),
    (r"a{,3}", "aaaaa", 0, "search"),
    (r"a{2,}", "a", 0, "search"),
    (r"a{2,}", "aaa", 0, "search"),
    (r"a{foo}", "a{foo}", 0, "search"),
    (r"a{,}", "a{,}", 0, "search"),
    # Escapes: octal, hex, unicode, shorthands, word boundaries
    (r"\0", "a\x00b", 0, "search"),
    (r"\101\102", "zABy", 0, "search"),
    (r"\x61\x62", "cabd", 0, "search"),
    (r"\u03b1\u03b2", "z\u03b1\u03b2y", 0, "search"),
    (r"\U000003b3", "x\u03b3y", 0, "search"),
    (r"\d+", "abc123def", 0, "search"),
    (r"\D+", "123abc456", 0, "search"),
    (r"\w+", "---foo_42---", 0, "search"),
    (r"\W+", "foo---bar", 0, "search"),
    (r"\s+", "a  \t\n b", 0, "search"),
    (r"\S+", "  hello  ", 0, "search"),
    (r"\bword\b", "aword wordb word!", 0, "search"),
    (r"\Bword\B", "word swordy", 0, "search"),
    # Unicode vs ASCII flag
    (r"\w+", "caf\u00e9_1", 0, "search"),
    (r"\w+", "caf\u00e9_1", re.ASCII, "search"),
    (r"(?a)\w+", "caf\u00e9_1", 0, "search"),
    (r"(?a:\w+)", "caf\u00e9_1", 0, "search"),
    # Multiline ^ and $ vs \A and \Z
    (r"^line", "first\nline2\nlast", 0, "search"),
    (r"^line", "first\nline2\nlast", re.MULTILINE, "search"),
    (r"\Aline", "first\nline2\nlast", re.MULTILINE, "search"),
    (r"first$", "first\nsecond", 0, "search"),
    (r"first$", "first\nsecond", re.MULTILINE, "search"),
    (r"first\Z", "first\nsecond", re.MULTILINE, "search"),
    # Named groups & numbered/named backreferences
    (r"(\w+)\s+\1", "the the quick", 0, "search"),
    (r"(?i)(\w+)\s+\1", "The the quick", 0, "search"),
    (r"(?P<tag>[a-z]+)>(.*?)</(?P=tag)", "<b>hi</b>", 0, "search"),
    (r"(?P<tag>[a-z]+)>(.*?)</(?P=tag)", "<b>hi</i>", 0, "search"),
    (r"(a)(b)\2\1", "xabbay", 0, "search"),
    (r"((a)\2)+", "aaaa", 0, "search"),
    # Positive & negative lookahead
    (r"foo(?=bar)", "foobaz foobar", 0, "search"),
    (r"foo(?!bar)", "foobar foobaz", 0, "search"),
    (r"(?=(\d+))\d{3}", "12345", 0, "search"),
    (r"^(?=.*[A-Z])(?=.*\d)[A-Za-z\d]{6,}$", "abc123", 0, "fullmatch"),
    (r"^(?=.*[A-Z])(?=.*\d)[A-Za-z\d]{6,}$", "Abc123", 0, "fullmatch"),
    # Fixed-width positive & negative lookbehind
    (r"(?<=abc)def", "abcdef", 0, "search"),
    (r"(?<=abc)def", "abxdef", 0, "search"),
    (r"(?<!abc)def", "abcdef xdef", 0, "search"),
    (r"(?<=foo|bar)baz", "foobaz", 0, "search"),
    (r"(?<=foo|bar)baz", "barbaz", 0, "search"),
    (r"(?<=foo|bar)baz", "quxbaz", 0, "search"),
    (r"(?<=(\d\d))x", "99x", 0, "search"),
    (r"(?<!\d{2})x", "12x 3x", 0, "search"),
    # Conditionals (?(id/name)yes|no)
    (r"(<)?(\w+@\w+(?:\.\w+)+)(?(1)>|$)", "<user@host.com>", 0, "fullmatch"),
    (r"(<)?(\w+@\w+(?:\.\w+)+)(?(1)>|$)", "user@host.com", 0, "fullmatch"),
    (r"(<)?(\w+@\w+(?:\.\w+)+)(?(1)>|$)", "<user@host.com", 0, "fullmatch"),
    (r"(<)?(\w+@\w+(?:\.\w+)+)(?(1)>|$)", "user@host.com>", 0, "fullmatch"),
    (r"(?P<q>['\"])?abc(?(q)(?P=q)|!)", "'abc'", 0, "fullmatch"),
    (r"(?P<q>['\"])?abc(?(q)(?P=q)|!)", "abc!", 0, "fullmatch"),
    (r"(?P<q>['\"])?abc(?(q)(?P=q)|!)", "'abc!", 0, "fullmatch"),
    (r"(a)?b(?(1)c)", "abc", 0, "fullmatch"),
    (r"(a)?b(?(1)c)", "b", 0, "fullmatch"),
    (r"(a)?b(?(1)c)", "ab", 0, "fullmatch"),
    # Atomic groups (?>...) & possessive quantifiers *+ ++ ?+ {m,n}+ (Python 3.11+)
    (r"(?>a+)a", "aaaa", 0, "search"),
    (r"(?:a+)a", "aaaa", 0, "search"),
    (r"(?>ab|a)b", "ab", 0, "search"),
    (r"(?>ab|a)b", "abb", 0, "search"),
    (r"a++a", "aaaa", 0, "search"),
    (r"a++b", "aaaab", 0, "search"),
    (r"a*+a", "aaaa", 0, "search"),
    (r"a?+a", "a", 0, "search"),
    (r"a?+a", "aa", 0, "search"),
    (r"a{1,3}+a", "aaa", 0, "search"),
    (r"a{1,3}+a", "aaaa", 0, "search"),
    # Inline global & scoped flags + comments + VERBOSE
    (r"(?i)hello", "HeLLo", 0, "search"),
    (r"(?i)(?m)^hello$", "x\nHeLLo\ny", 0, "search"),
    (r"(?i:foo)bar", "FOObar", 0, "search"),
    (r"(?i:foo)bar", "FOOBAR", 0, "search"),
    (r"(?-i:foo)bar", "fooBAR", re.IGNORECASE, "search"),
    (r"(?-i:foo)bar", "FOOBAR", re.IGNORECASE, "search"),
    (r"(?s:a.b).c", "a\nb\nc", 0, "search"),
    (r"(?s:a.b).c", "a\nbxc", 0, "search"),
    (r"a(?#comment here)b", "ab", 0, "search"),
    (r"""
        (?P<year>\d{4})   # 4-digit year
        -
        (?P<month>\d{2})  # 2-digit month
        -
        (?P<day>\d{2})    # 2-digit day
    """, "date=2026-12-02!", re.VERBOSE, "search"),
    # Match & fullmatch modes
    (r"\d+", "123abc", 0, "match"),
    (r"\d+", "abc123", 0, "match"),
    (r"\d+", "123abc", 0, "fullmatch"),
    (r"\d+", "12345", 0, "fullmatch"),
]

print("case_count:", len(CASES))
for idx, (pat, txt, flg, mode) in enumerate(CASES):
    c = re.compile(pat, flg)
    m = getattr(c, mode)(txt)
    if m is None:
        print(idx, None)
    else:
        print(idx, m.span(), m.groups(), m.lastindex, m.lastgroup)
"#;
    assert_dual_backend_parity("re_160", src, &dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase32_bytes_pattern_match_api_and_errors_parity() {
    let dir = fresh_dir("re_api");
    let src = r#"
import re

# 1. Pattern & Match full API (`pos`, `endpos`, `__getitem__`, `group`, `groups`, `groupdict`, `expand`)
p = re.compile(r"(?P<key>\w+)=(?P<val>\d+)(?:-(?P<tag>[a-z]+))?")
print("pat_attrs:", p.pattern, p.flags, p.groups, p.groupindex)
s = "prefix alpha=42 beta=99-ok suffix"
m1 = p.search(s)
print("m1:", m1.group(), m1.group(0), m1.group(1), m1.group("val"), m1.group(1, "val", 3))
print("m1_idx:", m1[0], m1[1], m1["key"], m1["tag"])
print("m1_meta:", m1.groups("-"), m1.groupdict("N/A"), m1.span(), m1.span(1), m1.span(3), m1.start(2), m1.end(2))
print("m1_last:", m1.lastindex, m1.lastgroup, m1.pos, m1.endpos, m1.re.pattern, bool(m1))
print("m1_expand:", m1.expand(r"[\g<key>->\2|\g<0>]"))

m2 = p.search(s, 16, 26)
print("m2_pos:", m2.group(0), m2.pos, m2.endpos, m2.groups(), m2.lastindex, m2.lastgroup)
print("m3_none:", p.match(s, 7, 15).group(0), p.fullmatch(s, 7, 15).group(0), p.fullmatch(s, 7, 16))
print("findall_slice:", p.findall(s, 7, 26))
print("finditer_spans:", [(m.group("key"), m.span()) for m in p.finditer(s)])

# 2. sub / subn with templates, callables, count, and zero-width matches
print("sub_tmpl:", re.sub(r"(?P<w>\w+)=(\d+)", r"\g<w>:\2(\g<0>)", "a=1 b=2 c=3", count=2))
print("subn_cb:", re.subn(r"\d+", lambda m: str(int(m.group(0)) * 10), "x1 y22 z333"))
print("sub_zw:", re.sub(r"x*", "-", "abxd"))
print("findall_zw:", re.findall(r"x*", "abxd"))
print("split_b:", re.split(r"\b", "a b"))
print("split_x:", re.split(r"x*", "axbc"))
print("split_cap:", re.split(r"(,)|(;)", "a,b;c,d", maxsplit=2))

# 3. bytes patterns end-to-end
bp = re.compile(rb"(?P<k>[a-z]+):(\d+)", re.IGNORECASE)
print("bp_attrs:", bp.pattern, bp.flags, bp.groups, bp.groupindex)
bm = bp.search(b"HDR Key:123 END")
print("bm:", bm.group(0), bm.group("k"), bm.group(2), bm.span(), bm.lastindex, bm.lastgroup)
print("bm_expand:", bm.expand(rb"\g<k>=\2"))
print("b_findall:", re.findall(rb"(\w+)=(\d+)", b"a=1 b=2"))
print("b_subn:", re.subn(rb"\d+", lambda m: m.group(0) + b"0", b"v1 v22"))
print("b_split:", re.split(rb"(\s+)", b"one  two\tthree"))
print("b_backref:", re.search(rb"(\w+)-\1", b"ab-cd ef-ef").group(0))
print("b_lookbehind:", re.search(rb"(?<=pre_)\d+", b"pre_777").group(0))

# 4. re.escape exact parity for str and bytes + re.purge + re.compile(compiled)
print("escape_str:", repr(re.escape("a.b+c? (x)[y] \t\n #~")))
print("escape_bytes:", repr(re.escape(b"a.b c\n")))
print("compile_idem:", re.compile(p).pattern == p.pattern)
re.purge()

# 5. re.error / re.PatternError & type/flag validation
print("err_alias:", re.error is re.PatternError)
bad_patterns = [
    r"(abc",
    r"abc)",
    r"[z-a]",
    r"[abc",
    r"a**",
    r"(?<=a+)b",
    r"(?P<x>a)(?P<x>b)",
    r"(?P=missing)",
    r"(a\1)",
    r"\9",
    r"a(?i)b",
]
err_results = []
for bp_str in bad_patterns:
    try:
        re.compile(bp_str)
        err_results.append("NO_ERR")
    except re.error as e:
        err_results.append((isinstance(e, re.PatternError), isinstance(e.msg, str) and len(e.msg) > 0, e.pos is not None, e.lineno == 1))
print("bad_patterns:", err_results)

# Type & flag errors
type_errs = []
for fn in [
    lambda: re.search("a", b"a"),
    lambda: re.search(b"a", "a"),
    lambda: re.compile(b"a", re.UNICODE),
    lambda: re.compile("a", re.LOCALE),
    lambda: re.compile("a", re.ASCII | re.UNICODE),
    lambda: re.compile(p, re.IGNORECASE),
]:
    try:
        fn()
        type_errs.append("OK")
    except (TypeError, ValueError) as e:
        type_errs.append(type(e).__name__)
print("type_flag_errs:", type_errs)
"#;
    assert_dual_backend_parity("re_api", src, &dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn phase32_pikevm_redos_immunity_and_throughput_gate() {
    let dir = fresh_dir("re_redos");
    // Classic catastrophic ReDoS patterns that hang exponential backtracking engines
    // for > 10^9 steps on n=30..40, executed cleanly in linear time by PikeVM!
    let src = r#"
import re

p1 = re.compile(r"(a+)+b")
p2 = re.compile(r"(a|aa)+b")
r1 = p1.search("a" * 35 + "c")
r2 = p2.search("a" * 35 + "c")
r3 = p1.search("a" * 35 + "b")
print("redos:", r1, r2, r3.span())

# 2000-record structured regex scan (json_regex-style workload)
pat = re.compile(r"item_(\d+):([a-z]+)=([0-9]+)")
lines = [f"hdr item_{i}:val={i * 7} tail" for i in range(2000)]
total = 0
for line in lines:
    m = pat.search(line)
    if m:
        total += int(m.group(1)) + int(m.group(3))
print("scan_total:", total)
"#;
    let (clif_out, clif_secs) = run_aot_timed("re_redos", src, &dir, CodegenBackend::Cranelift);
    let (llvm_out, llvm_secs) = run_aot_timed("re_redos", src, &dir, CodegenBackend::Llvm);
    let expected = "redos: None None (0, 36)\nscan_total: 15992000\n";
    assert_eq!(clif_out, expected, "Cranelift ReDoS/scan output mismatch");
    assert_eq!(llvm_out, expected, "LLVM ReDoS/scan output mismatch");
    assert!(
        clif_secs < 1.0 && llvm_secs < 1.0,
        "PikeVM ReDoS/scan took too long: clif={clif_secs:.3}s llvm={llvm_secs:.3}s"
    );
    let _ = fs::remove_dir_all(&dir);
}
